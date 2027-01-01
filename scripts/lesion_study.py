"""The lesion study on a tiny brain trained for it: which part of the brain does which job?

    OMP_NUM_THREADS=1 nice -n 10 python scripts/lesion_study.py                # train (or reuse), measure, draw
    python scripts/lesion_study.py --cache /tmp/lesions --rounds 120           # where the trained brain is kept
    python scripts/lesion_study.py --draw-only                                 # redraw docs/img from the JSON
    python scripts/lesion_study.py --cache /tmp/s1 --seed 1 --rounds 900 --no-measures --out /tmp/s1/out
                                                                               # seed 1's brain and matrix
    python scripts/lesion_study.py --summarize /tmp/s0/out /tmp/s1/out /tmp/s2/out   # several seeds, side by side

It trains a tiny brain with the life's senses and a body (``text,hearing,vision,scene``,
grown senses, the test suite's sizes) through the real paths the slow tests use: each round
one step of life in the fake room (``brain/embodiment/life.py``: rendered, the caregiver
guiding, the person talking), one step of the film, one of the books and one of speech
(``LifespanTrainer.step``), every gate open. The trained brain is kept in ``--cache`` (a
trainer checkpoint, opened with ``brain.checkpoint.load_payload``) and reused while its
settings are the same. ``--seed N`` trains it from seed N (each seed in a cache of its own: a cache
holding another seed's brain is trained over); without it the cache's brain is measured whatever
its seed, and a new one is trained from seed 0. ``--summarize`` reads several matrices (one per
seed) and gives each probe's intact score and each part's own jobs on each, and on how many each
job is counted; it pools nothing (``docs/lesions.md``).

Then the dissociation matrix (``brain/eval/lesions.py``, the probes of
``brain/eval/lesion_probes.py``): every part of the map lesioned in turn, every probe run;
and the experiment's own measures under the lesions that should and should not matter to
them (``experiment``: the self-state ablation, the injection battery, self/other, the drift
of its felt state, the embodied measures, the memory battery). It writes
``docs/img/lesions.json`` and the heatmap ``docs/img/lesions-{light,dark}.svg``
(``draw``), and prints the matrix. ``docs/lesions.md`` reads it.

CPU only. A tiny brain says whether the parts of this wiring have separable jobs at all,
and which measures see which part; it does not say what a grown brain's parts do.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT, ROOT / "scripts", ROOT / "tests"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import torch  # noqa: E402

#: The tiny brain: the test suite's sizes (``tests/test_embodiment.py``'s ``tiny``), every
#: sense the life has and a body, grown senses, a learning rate a few hundred CPU steps move.
TINY = dict(modalities="text,hearing,vision,scene", rooms="4 social of 4 temperaments (moods spaced 60 s, settling 30 s; hunger 0.012, fatigue 0.006) + 2 feeding; a day every 75 ticks", model_dim=64, transformer_heads=4, memory_dim=96,
            transformer_layers=1, frame_encoder_layers=1, temporal_encoder_layers=1, auditory_layers=1,
            text_encoder_layers=1, language_production_layers=1, narrative_layers=1, video_frames=2,
            num_object_slots=3, image_size=32, patch_size=8, workspace_audio_tokens=4,
            workspace_text_tokens=4, workspace_memory_tokens=2, text_tokens=32, param_dtype="fp32",
            sequence_length=3, scene_objects=8, negative_queue_size=64, lifetime_experience_hours=1.0,
            episodic_capacity=2000, dropout=0.0, learning_rate=1e-3, warmup_steps=10)
#: What the study's life learns by living (``Living``), recorded with a trained brain so that a brain
#: trained without it is trained again: its cache was made by a life that did not.
LIVING = "the inner compass and the instincts learn by living"


class Living:
    """What the study's life learns from each moment it lives, as the life's own does: the inner
    compass's calibration, places and goals (``life.learn_compass``) and the instincts' gains
    (``life.tune_instincts``), both by their own rules and only while a day learns. The life's day
    learner (``brain/day_learning.py``: the fast weights on every layer and the nights that judge them)
    is not run here, as in every round of the study before it; without this the compass never learnt
    how far a turn turns it (its gain stays at birth's 0), so its heading never moved and the
    ``heading`` probe could only read chance."""

    learning = True

    def observe(self, outputs) -> None:
        """The day learner's record of a moment: nothing to record here."""

    def work(self) -> None:
        """The day learner's work between moments: none here."""


#: The resting moods of the four rooms' people (``FakeWorld``'s ``temperament``), and how often
#: something unseen moves a mood there, in seconds (``mood_news``; 900 for most people).
TEMPERAMENTS = (-0.4, 0.0, 0.4, 0.8)
MOOD_NEWS = 120.0
#: Seconds within which being answered again lifts her no further (``mood_spacing``): she talks
#: nearly every other tick here, and each answer lifting her kept her near delight all day. And
#: how fast she comes back to her resting mood (``mood_settle``, seconds to halfway; 420 for most
#: people): a room's day here is minutes long, and her bumps and let-downs pile up otherwise.
MOOD_SPACING = 60.0
MOOD_SETTLE = 30.0
#: How fast the social rooms' bodies grow hungry and tired, per tick: at 0.004 and 0.0002 its body
#: was hungry 0-11% of the time and never tired (the caregiver feeds it at 0.4 of hunger, puts
#: it to bed at 0.7 of fatigue), so "I am hungry" and "I am tired" were nearly never true there;
#: at these it is hungry 28-57% and tired 21-62% of the time.
HUNGER_RATE = 0.012
FATIGUE_RATE = 0.006
#: How many ticks a day of a being's life lasts in the rooms (``FakeWorld``'s ``day_ticks``): each
#: day it begins hungry or fed, rested or tired, its energy and rest drawn anew over their whole
#: range. Its body otherwise lived in a corner of how a body can feel: hungry in 13-20% of the
#: moments it said how it was, tired in 12-25%, neither in the first ~140 rounds (it began each
#: life fed and rested, and the caregiver feeds it at 0.6 of its energy), while what it says is
#: asked of every state (the ``selfreport`` probe draws each channel over its whole range): what
#: it learnt held where it had lived and not beyond (docs/training.md, round six: the felt body).
#: 75 ticks is 25 rounds: 36 days of a 900-round life.
DAY_TICKS = 75
#: Parts lesioned together as well as alone: two routes the map shows for one thing (the felt
#: state reaches the workspace through the thalamic relay and the insula, which now relays it
#: on (docs/brain-anatomy.md); the things in view through the eyes and through the scene).
TOGETHER = ("insula+thalamus", "visual_cortex+scene_cortex")
#: Rounds of training (each: a world, a film, a text and a speech step): the shortest that gave
#: signal (``docs/lesions.md``: at 900 rounds the workspace's readout no longer told views or
#: voices apart across surroundings).
ROUNDS = 300
OUT = ROOT / "docs" / "img"
#: The lesions each experiment measure is run under: the parts that should matter to it, and
#: some that should not.
EXPERIMENT_LESIONS = ("insula", "self_cortex", "thalamus", "visual_cortex", "auditory_cortex", "language_cortex",
                      "language_production", "scene_cortex", "basal_ganglia", "cerebellum", "hippocampus",
                      "motor_cortex")


# ------------------------------------------------------------------ the brain
def tiny_config(**changes):
    """The tiny brain's configuration."""
    from brain.config import Config

    settings = {k: v for k, v in {**TINY, **changes}.items() if k != "rooms"}
    return dataclasses.replace(Config(), **settings)


def corpora(folder: Path) -> Dict[str, Path]:
    """The synthetic film, books and speech the test suite trains on (``tests/synthetic.py``,
    ``tests/conftest.py``'s speech folder), written once into ``folder``."""
    from synthetic import write_books, write_film

    folder.mkdir(parents=True, exist_ok=True)
    film = folder / "sample.mp4"
    if not film.exists():
        write_film(film)
    books = folder / "books"
    if not (books / "book_a.txt").exists():
        books.mkdir(parents=True, exist_ok=True)
        write_books(books)
    speech = folder / "speech"
    if not (speech / "metadata.csv").exists():
        write_speech(speech)
    return {"film": film, "books": books, "speech": speech}


def write_speech(root: Path) -> Path:
    """An LJSpeech-shaped folder of tones at differing pitches (as the suite's fixture)."""
    import av
    import numpy as np

    (root / "wavs").mkdir(parents=True, exist_ok=True)
    rate, rows = 22_050, []
    for index, transcript in enumerate(["hello world", "the fox jumps", "she sells sea shells", "a b c"]):
        samples = int(rate * (1.0 + 0.5 * index))
        moment = np.arange(samples) / rate
        wave = (0.3 * np.sin(2 * math.pi * (150 + 30 * index) * moment)).astype(np.float32)
        container = av.open(str(root / "wavs" / f"utt{index}.wav"), mode="w")
        stream = container.add_stream("pcm_s16le", rate=rate)
        stream.layout = "mono"
        frame = av.AudioFrame.from_ndarray(wave.reshape(1, -1), format="fltp", layout="mono")
        frame.rate = rate
        for packet in stream.encode(frame):
            container.mux(packet)
        container.mux(stream.encode())
        container.close()
        rows.append(f"utt{index}|{transcript}|{transcript}")
    (root / "metadata.csv").write_text("\n".join(rows))
    return root


def train(cache: Path, rounds: int = ROUNDS, seed: int = 0, log: Callable[[str], None] = print):
    """Train the tiny brain ``rounds`` rounds (world, film, books, speech) and save it in
    ``cache`` as a trainer checkpoint with its configuration beside it; the trainer."""
    from brain.brain import Brain
    from brain.config import write_config_sidecar
    from brain.curriculum import Curriculum
    from brain.training import LifespanTrainer

    cfg = tiny_config()
    data = corpora(cache / "corpora")
    torch.manual_seed(seed)
    trainer = LifespanTrainer(Brain(cfg), cfg, torch.device("cpu"), total_steps=4 * rounds,
                              curriculum=Curriculum(cfg))
    one_round = lessons(trainer, cfg, data)
    began = time.time()
    for index in range(rounds):
        metrics = one_round()
        if (index + 1) % 25 == 0 or index == 0:
            log(f"  round {index + 1}/{rounds}  {time.time() - began:5.0f}s  world loss "
                f"{metrics['world'].get('loss', float('nan')):.3f}  text {metrics['text'].get('loss', float('nan')):.3f}")
    trainer.training_seconds = time.time() - began
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / "brain.pt"
    saved = trainer.save(path, keep=1)
    if not saved.get("saved", True):
        raise RuntimeError(f"the trained brain was not saved: {saved}")
    write_config_sidecar(cfg, path)
    (cache / "trained.json").write_text(json.dumps({"rounds": rounds, "seed": seed, "settings": TINY, "living": LIVING,
                                                    "seconds": round(trainer.training_seconds, 1)}))
    return trainer


def lessons(trainer, cfg, data: Dict[str, Path], step: Optional[Callable[[str, Callable[[], Any]], Any]] = None
            ) -> Callable[[], Dict[str, Dict[str, float]]]:
    """The study's training for ``trainer``: a function that trains one round (a stretch of life in
    the rooms, a film, a text and a speech step), every gate open, and returns each step's
    metrics. ``step(source, run)``: what runs each step (``objectives.Capture.step``, to see it);
    None: each runs as it is."""
    from torch.utils.data import DataLoader

    from brain.data import MediaWindowDataset, SpeechCorpusDataset, TextCorpusDataset
    from brain.embodiment.fake_world import FakeWorld
    from brain.embodiment.life import Life

    trainer.curriculum.experience_seconds = cfg.target_experience_seconds * 0.9   # every gate open
    # Four rooms with the person (talk, her moods, things moved) and two kitchens where it gets
    # hungry fast and the caregiver feeds it (``FakeWorld.feeding``, as the feeding tests live):
    # without them hunger was rare, and nothing taught its aim to follow it. The four people are
    # of four temperaments, low to cheerful, with moodier days than most (``TEMPERAMENTS``), and
    # being answered lifts them at most once a minute: with one mostly content Ada, delighted by
    # every answer, its reading of feelings learned one mood. Hunger rises and tiredness builds
    # through a stretch (``HUNGER_RATE``, ``FATIGUE_RATE``), so how it is varies and follows from
    # how it was: something for its self-model to predict and for it to say. Each day of its life
    # (``DAY_TICKS``) it begins hungry or fed, rested or tired, so what it says is learnt over the
    # whole of how a body can feel, from the first rounds.
    worlds = [FakeWorld(seed=i, render=True, chatter=0.3, person_moves=0.2, social=True,
                        hunger_rate=HUNGER_RATE, fatigue_rate=FATIGUE_RATE, temperament=TEMPERAMENTS[i],
                        mood_news=MOOD_NEWS,
                        mood_spacing=MOOD_SPACING, mood_settle=MOOD_SETTLE, day_ticks=DAY_TICKS)
              for i in range(4)]
    worlds += [FakeWorld.feeding(seed=10 + i, render=True, day_ticks=DAY_TICKS) for i in range(2)]
    life = Life(trainer, worlds, guidance=0.5, day=Living())
    loaders = {
        "media": DataLoader(MediaWindowDataset(data["film"], cfg, sequence_length=3), batch_size=2),
        "text": DataLoader(TextCorpusDataset(data["books"], cfg, sequence_length=2), batch_size=2),
        "speech": DataLoader(SpeechCorpusDataset(data["speech"], cfg), batch_size=2,
                             collate_fn=SpeechCorpusDataset.collate),
    }
    streams = {name: iter(loader) for name, loader in loaders.items()}
    run = step or (lambda source, go: go())

    def batch(name):
        try:
            return next(streams[name])
        except StopIteration:
            streams[name] = iter(loaders[name])
            return next(streams[name])

    def one_round() -> Dict[str, Dict[str, float]]:
        metrics = {"world": run("world", life.step)}
        for name in ("media", "text", "speech"):
            metrics[name] = run(name, lambda name=name: trainer.step(name, batch(name)))
        return metrics
    return one_round


def load(cache: Path):
    """The trained brain from ``cache``: ``(brain, narrative, cfg, payload, trained)`` (opened
    with ``brain.checkpoint.load_payload``), or None when there is none for these settings."""
    from brain.brain import Brain
    from brain.checkpoint import load_compatible, load_payload
    from brain.config import read_config_sidecar
    from brain.interface.continuity import Life

    path, info = cache / "brain.pt", cache / "trained.json"
    if not path.exists() or not info.exists():
        return None
    trained = json.loads(info.read_text())
    if trained.get("settings") != json.loads(json.dumps(TINY)) or trained.get("living") != LIVING:
        return None
    cfg = read_config_sidecar(path) or tiny_config()
    payload = load_payload(path, map_location="cpu")
    torch.manual_seed(0)
    brain = Brain(cfg)
    load_compatible(brain, payload["model"])
    # And its self-loop's running scales, as the life carries them: a fresh loop is in its
    # warm-up, where every felt surprise is the ordinary 0.5, so nothing the probes ask of it
    # (noradrenaline after the unexpected) could follow its own surprise.
    brain.self_system.load_state(payload.get("self_system", {}) or {})
    brain.eval()
    life = Life.from_checkpoint(payload, cfg, torch.device("cpu"), model=brain, target=False)
    return brain, life.narrative, cfg, payload, trained


def trained_brain(cache: Path, rounds: int = ROUNDS, log: Callable[[str], None] = print,
                  seed: Optional[int] = None):
    """The trained tiny brain from ``cache``, training it first when there is none (or its
    settings or rounds changed, or it was trained from another ``seed`` than the one asked; None:
    any, and seed 0 for a new one)."""
    found = load(cache)
    if found is not None and found[4].get("rounds") == rounds and \
            (seed is None or int(found[4].get("seed", 0)) == int(seed)):
        return found
    seed = 0 if seed is None else int(seed)
    log(f"training the tiny brain: {rounds} rounds, seed {seed}")
    train(cache, rounds, seed=seed, log=log)
    return load(cache)


def bench_for(brain, narrative, cfg, payload):
    """The probes' bench for the trained brain, as it lives: its world model's EMA copy to grade
    predictions against, and the telemetry, drives and age a conversation carries for it."""
    from brain.eval.lesion_probes import Bench
    from brain.interface.continuity import Continuity, Life
    from brain.memory import MindState

    life = Life.from_checkpoint(payload, cfg, torch.device("cpu"), model=brain, target=True)
    context = Continuity(cfg, life).inputs(MindState(), 1, torch.device("cpu"), cfg.torch_dtype)
    return Bench(brain, cfg, narrative, seed=0, target=life.target, context=context)


# ------------------------------------------------------------------ the experiment's measures
def session_for(brain, cfg, payload):
    """A conversation with the trained brain (the life it was trained in carried)."""
    from brain.interface import InteractionSession
    from brain.interface.continuity import Life

    life = Life.from_checkpoint(payload, cfg, torch.device("cpu"), model=brain, target=False)
    session = InteractionSession(brain, cfg, torch.device("cpu"), ear_backend="learned", life=life)
    session.perceive("hello")
    return session


#: What each experiment measure should do under each lesion: "changes" (it measures that
#: part, so losing it must show), "holds" (it does not, so losing it must not). A lesion not
#: listed for a measure is run and reported without an expectation.
EXPECT: Dict[str, Dict[str, str]] = {
    "selfstate": {"insula": "changes", "basal_ganglia": "changes", "visual_cortex": "holds",
                  "auditory_cortex": "holds", "cerebellum": "holds", "motor_cortex": "holds"},
    "awareness": {"insula": "changes", "visual_cortex": "holds", "motor_cortex": "holds",
                  "basal_ganglia": "holds"},
    "drift": {"insula": "changes", "visual_cortex": "holds", "motor_cortex": "holds",
              "auditory_cortex": "holds"},
    "embodied": {"motor_cortex": "changes", "scene_cortex": "changes", "visual_cortex": "changes",
                 "auditory_cortex": "holds", "language_production": "holds"},
    "selfother": {"language_production": "changes", "language_cortex": "changes", "visual_cortex": "holds",
                  "motor_cortex": "holds"},
    "memory": {"hippocampus": "changes", "visual_cortex": "holds"},
}


def experiment_measures(brain, narrative, cfg, payload, lesions: Sequence[str] = EXPERIMENT_LESIONS,
                        quick: bool = False, log: Callable[[str], None] = print) -> Dict[str, Any]:
    """The experiment's own measures, intact and under each lesion: each measure's headline
    number and verdict, with whether it moved as it should (``EXPECT``). The means each lesion
    gives are recorded over the probes' moments and the measures' own, intact."""
    from brain.eval import lesions as L
    from brain.eval.lesion_probes import PROBES

    harness = L.Harness(brain, narrative)
    bench = bench_for(brain, narrative, cfg, payload)
    with harness.recording():
        for probe in PROBES:
            if not probe.costly:
                bench.score(probe)
        _measures(brain, cfg, payload, quick)
    results: Dict[str, Dict[str, Any]] = {}
    for condition in ("intact",) + tuple(lesions):
        started = time.time()
        context = harness.lesioned() if condition == "intact" else harness.lesioned(condition)
        with context:
            results[condition] = _measures(brain, cfg, payload, quick)
        log(f"  measures with {condition}: {time.time() - started:.1f}s")
    return judge(results)


def _measures(brain, cfg, payload, quick: bool) -> Dict[str, Any]:
    """Each measure once on a fresh session of the brain as it is now: its headline."""
    from brain.agency.mind import Mind
    from brain.research import batteries

    out: Dict[str, Any] = {}
    torch.manual_seed(0)
    # Each measure at a size that runs a dozen times in minutes (``--quick``: its smoke size).
    small = {"selfstate": {"permutations": 200 if quick else 500},
             "awareness": {"null_draws": 19, "others": False},
             "drift": {"texts": list(batteries.DRIFT_TEXTS[: 6 if quick else 8])},
             "selfother": {"per_structure": 2 if quick else 3, "draws": 50 if quick else 100},
             "embodied": {"episodes": 2},
             "memory": {"quick": True}}
    for name, args in small.items():
        mind = Mind(session_for(brain, cfg, payload))
        try:
            row = batteries.measure(name, batteries.Context(mind=mind, seed=0), args)
            out[name] = {"summary": row["summary"], "headline": headline(name, row["result"])}
        except Exception as error:  # noqa: BLE001 — a measure that fails under a lesion is a finding
            out[name] = {"error": f"{type(error).__name__}: {error}"}
    return out


def carried(brain, cfg, payload, quick: bool = False, log: Callable[[str], None] = print) -> Dict[str, Any]:
    """Each measure of the self as a fork runs it (``Context(forked=True)``): its summary and what
    carried it (``batteries``' ``carried_by``: the result again with each part it claims silenced)."""
    from brain.agency.mind import Mind
    from brain.research import batteries

    sizes = {"selfstate": {"permutations": 200 if quick else 500},
             "awareness": {"null_draws": 19, "others": False},
             "drift": {"texts": list(batteries.DRIFT_TEXTS[:8])},
             "selfother": {"per_structure": 2 if quick else 3, "draws": 50 if quick else 100},
             "embodied": {"episodes": 2},
             "own_voice": {"ticks": 120 if quick else 240}}
    out: Dict[str, Any] = {}
    for name, args in sizes.items():
        if name not in batteries.BATTERIES or not batteries.BATTERIES[name].claims:
            continue
        started = time.time()
        torch.manual_seed(0)
        mind = Mind(session_for(brain, cfg, payload))
        try:
            row = batteries.measure(name, batteries.Context(mind=mind, seed=0, forked=True), args)
            out[name] = {"summary": row["summary"], "headline": headline(name, row["result"]),
                         "carried_by": row.get("carried_by")}
        except Exception as error:  # noqa: BLE001 — a measure that cannot run here is a finding
            out[name] = {"error": f"{type(error).__name__}: {error}"}
        log(f"  {name} with what carried it: {time.time() - started:.1f}s")
    return out


def headline(name: str, result: Dict[str, Any]) -> Dict[str, Any]:
    """Each measure's one number and its verdict, the way it reports itself."""
    if name == "selfstate":
        if result.get("verdict") == "not enough data":
            return {"value": None, "verdict": result.get("verdict")}
        return {"value": result["neutral"]["tv"], "p": result["neutral"]["p"], "verdict": result["verdict"],
                "what": "share of its choices that change with neutral self tokens"}
    if name == "awareness":
        injection = result.get("injection") or {}
        trained = (injection.get("by_training") or {}).get("trained") or {}
        detection = injection.get("detection") or {}
        if trained.get("auroc") is not None:
            return {"value": trained["auroc"], "verdict": trained.get("verdict"),
                    "what": "its sense of disturbance detecting injections of the kinds it was trained "
                            "to notice (AUROC; the held-out kinds are at chance on a tiny brain)"}
        return {"value": detection.get("auroc_on_unseen_kinds"), "verdict": injection.get("verdict"),
                "what": "its sense of disturbance detecting injections (AUROC, unseen kinds)"}
    if name == "drift":
        felt = result.get("felt") or {}
        rises = [float(v.get("rise", 0.0)) for v in felt.values()]
        return {"value": sum(rises) / len(rises) if rises else None,
                "what": "mean rise of its disturbance channel when a stream is perturbed"}
    if name == "embodied":
        if "missing" in result:
            return {"value": None, "verdict": result.get("verdict")}
        passed = [bool((result.get(k) or {}).get("passed")) for k in ("mark", "contingency", "agency", "ownership")]
        agency = (result.get("agency") or {})
        return {"value": agency.get("auroc", agency.get("statistic")), "passed": passed,
                "what": "agency (AUROC) and the four verdicts: mark, contingency, agency, ownership"}
    if name == "selfother":
        held = (result.get("held_out") or {}).get("families") or {}
        accuracies = [v.get("accuracy") for v in held.values() if isinstance(v, dict) and v.get("accuracy") is not None]
        return {"value": sum(accuracies) / len(accuracies) if accuracies else None,
                "what": "mean held-out accuracy over who said it, how it knows, what others believe"}
    if name == "memory":
        curve = (result.get("forgetting") or {}).get("curve") or {}
        values = [row.get("hybrid") for row in curve.values() if row.get("hybrid") is not None]
        hippocampus = result.get("hippocampus") or {}
        return {"value": hippocampus.get("recall"),
                "verdict": None if "recall" not in hippocampus else
                ("above chance" if hippocampus.get("above_chance") else "at chance"),
                "chance": hippocampus.get("chance"),
                "life_memory": sum(values) / len(values) if values else None,
                "what": "its hippocampus recalling the episode a cue came from (the brain's own memory); "
                        "beside it, exact recall over the life-memory system's forgetting curve"}
    return {}


def judge(results: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Each measure under each lesion against intact, and whether that is what it should do."""
    intact = results["intact"]
    rows: List[Dict[str, Any]] = []
    for condition, measured in results.items():
        if condition == "intact":
            continue
        for name, entry in measured.items():
            base = intact.get(name, {})
            expected = EXPECT.get(name, {}).get(condition)
            row = {"measure": name, "lesion": condition, "expected": expected}
            if "error" in entry or "error" in base:
                row.update(observed="error", error=entry.get("error") or base.get("error"))
                row["passed"] = expected == "changes" if expected else None
                rows.append(row)
                continue
            a, b = base["headline"], entry["headline"]
            changed = _changed(a, b)
            row.update(intact=a.get("value"), lesioned=b.get("value"), intact_verdict=a.get("verdict"),
                       lesioned_verdict=b.get("verdict"), observed="changes" if changed else "holds")
            row["passed"] = None if expected is None else (row["observed"] == expected)
            nothing = a.get("verdict") in ("at chance", "not enough data") or (
                a.get("verdict") is None and a.get("passed") is None and a.get("value") is not None
                and abs(float(a["value"])) < CHANGE / 10)
            if expected == "changes" and not changed and nothing:
                # Nothing above chance intact (or, with no verdict, nothing at all): there is
                # nothing for the lesion to take away.
                row["passed"] = None
                row["note"] = "intact at chance: no loss to show on this brain"
            rows.append(row)
            continue
            rows.append(row)
    return {"intact": {k: v.get("headline", v) for k, v in intact.items()}, "rows": rows,
            "rule": "changes: its verdict differs from intact, or its number moved by more than "
                    f"{CHANGE:g} (a fifth of its range: 0-1 shares, AUROC, accuracy)"}


#: How far a measure's number must move to count as changed.
CHANGE = 0.2


def _changed(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    if a.get("verdict") != b.get("verdict") or a.get("passed") != b.get("passed"):
        return True
    x, y = a.get("value"), b.get("value")
    if x is None or y is None:
        return (x is None) != (y is None)
    return abs(float(x) - float(y)) > CHANGE


class ReadsItself(torch.nn.Module):
    """The positive control for the self-state measure (as ``tests/test_selfstate.py`` builds it,
    but reading how the self tokens differ from a default self-state's, scaled to unit length:
    the trained tiny brain's self tokens differ so little from state to state that a reading of
    their raw mean chooses the same for every state): a linear reading of the mean self token
    the workspace was given this moment, so its self-state drives its choices by construction."""

    def __init__(self, model, gain: float = 3.0, seed: int = 1):
        super().__init__()
        self.inner = model.basal_ganglia
        width = model.cfg.model_dim
        actions = self.inner(torch.zeros(1, model.cfg.memory_dim))[0].shape[-1]
        self.register_buffer("read", torch.randn(width, actions, generator=torch.Generator().manual_seed(seed)))
        from brain.selfhood.system import neutral_tokens

        # Read against a default self-state, its difference scaled to unit length: the trained
        # tiny brain's self tokens differ little from state to state, and the control is of the
        # measure, not of how far apart this brain's states are.
        with torch.no_grad():
            self.register_buffer("neutral", neutral_tokens(model.self_system, 1, torch.device("cpu"),
                                                           torch.float32).float().mean(1))
        self.gain = gain
        self.seen = None
        model.prefrontal_cortex.register_forward_pre_hook(self._saw, with_kwargs=True)

    def _saw(self, module, args, kwargs):
        self.seen = kwargs.get("self_tokens")

    def forward(self, x):
        """The reading of the self tokens as its logits; the inner policy's value."""
        logits, value = self.inner(x)
        if self.seen is not None:
            difference = self.seen.float().mean(1) - self.neutral
            unit = difference / difference.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            logits = self.gain * (unit @ self.read).to(logits.dtype)
        return logits, value

    def policy(self, memory, temperature: float = 1.0):
        """What it would choose (``BasalGanglia.policy``'s reading, of this reading's logits): the
        logits, the value, the probabilities at ``temperature`` and the most probable action."""
        logits, value = self(memory)
        probabilities = (logits / max(temperature, 1e-6)).softmax(dim=-1)
        return {"logits": logits, "value": value, "probabilities": probabilities,
                "choice": probabilities.argmax(dim=-1)}


#: The lesions the positive control is run under, and what the self-state measure should do.
CONTROL_EXPECT = {"insula": "changes", "insula.encoder": "changes", "visual_cortex": "holds",
                  "auditory_cortex": "holds", "motor_cortex": "holds", "thalamus": "holds"}


def positive_control(brain, cfg, quick: bool = False) -> Dict[str, Any]:
    """The self-state measure on a copy of the brain whose policy is built to read its self
    tokens (``ReadsItself``): intact it must find the effect; with the self (or the encoder that
    makes its tokens) lesioned it must lose it; with parts that do not carry the self it must keep
    it. Its own verdict and effect, and its shuffled arm's (which state, not whether)."""
    import copy

    from brain.eval import lesions as L
    from brain.eval import selfstate
    from brain.interface import InteractionSession

    built = copy.deepcopy(brain)
    built.basal_ganglia = ReadsItself(built)
    harness = L.Harness(built, None, subparts=("insula.encoder",))
    permutations = 300 if quick else 1000

    def measured():
        session = InteractionSession(built, cfg, torch.device("cpu"))
        result = selfstate.measure(session, permutations=permutations, seed=0)
        return {"verdict": result["verdict"], "effect": result.get("effect"),
                "shuffled_verdict": (result.get("shuffled") or {}).get("verdict"),
                "shuffled_effect": (result.get("shuffled") or {}).get("tv")}
    with harness.recording():
        intact = measured()
    rows = []
    for key, expected in CONTROL_EXPECT.items():
        with harness.lesioned(key):
            got = measured()
        changed = got["verdict"] != intact["verdict"] or got["shuffled_verdict"] != intact["shuffled_verdict"]
        rows.append({"lesion": key, "expected": expected, **got, "observed": "changes" if changed else "holds",
                     "passed": ("changes" if changed else "holds") == expected})
    return {"intact": intact, "rows": rows,
            "what": "the self-state measure (brain/eval/selfstate.py) on the brain with a policy built to "
                    "read its self tokens: whether the measure sees the lesions it should"}


# ------------------------------------------------------------------ the study
def study(cache: Path, rounds: int = ROUNDS, quick: bool = False, measures: bool = True,
          log: Callable[[str], None] = print, seed: Optional[int] = None) -> Dict[str, Any]:
    """Train (or reuse) the tiny brain (from ``seed``: ``trained_brain``), run the matrix (and the
    self-system's parts, and the experiment's measures under lesions); the whole result."""
    from brain.eval import lesions as L

    began = time.time()
    brain, narrative, cfg, payload, trained = trained_brain(cache, rounds, log=log, seed=seed)
    # The self's regions' own parts (docs/brain-anatomy.md): what each region holds, apart.
    subparts = [f"{region}.{name}" for region in ("insula", "amygdala", "anterior_cingulate", "parietal")
                if getattr(brain, region, None) is not None
                for name, _ in getattr(brain, region).named_children()]
    harness = L.Harness(brain, narrative, subparts=subparts)
    bench = bench_for(brain, narrative, cfg, payload)
    keys = harness.keys() + [k for k in TOGETHER if all(p in harness.parts for p in k.split("+"))]
    matrix = L.run_matrix(harness, bench, parts=keys, draws=500 if quick else L.DRAWS,
                          permutations=500 if quick else L.PERMUTATIONS, log=log)
    result: Dict[str, Any] = {
        "about": "The lesion study (scripts/lesion_study.py) on a tiny brain trained for it: every part "
                 "of the map silenced in turn, every probe run (brain/eval/lesions.py, "
                 "brain/eval/lesion_probes.py).",
        "brain": {"settings": trained["settings"], "rounds": trained["rounds"],
                  "seed": trained.get("seed", 0), "training_seconds": trained.get("seconds"),
                  "parameters": int(sum(p.numel() for p in brain.parameters())),
                  "steps": int(payload.get("steps", 0))},
        **matrix,
    }
    if measures:
        result["experiment"] = experiment_measures(brain, narrative, cfg, payload, quick=quick, log=log)
        result["experiment"]["positive_control"] = positive_control(brain, cfg, quick=quick)
        result["experiment"]["carried_by"] = carried(brain, cfg, payload, quick=quick, log=log)
    result["seconds"] = round(time.time() - began, 1)
    return result


def seeds(results: Sequence[Dict[str, Any]], names: Optional[Sequence[str]] = None) -> List[str]:
    """Several matrices side by side (one per seed, as ``write`` leaves them): each probe's intact
    score on each (``*`` above chance), and each part's own jobs (and jobs the table puts elsewhere)
    on each, with on how many of them each job is counted; for a changed probe, its other readings
    the same way. Nothing is pooled: a job counted on every seed is the claim three seeds can make."""
    names = list(names or [str(r.get("brain", {}).get("seed", i)) for i, r in enumerate(results)])
    out = ["Intact (* above chance): " + " | ".join(f"seed {n}" for n in names)]
    probes = [n for n in results[0]["probes"] if all(n in r["probes"] for r in results)]

    def scores(entries):
        return " | ".join("—" if e.get("intact") is None else f"{e['intact']:6.2f}{'*' if e.get('above_chance') else ' '}"
                          for e in entries)
    for name in probes:
        out.append(f"  {name:19s} {scores([r['probes'][name] for r in results])}")
        for version in (results[0].get("readings") or {}):
            if all(name in (r.get("readings") or {}).get(version, {}).get("probes", {}) for r in results):
                entries = [r["readings"][version]["probes"][name] for r in results]
                out.append(f"  {name + ' (' + version + ')':19s} {scores(entries)}")
    out.append("")
    out.append("Jobs counted (own, or [elsewhere]), and on how many seeds:")
    for version in [None] + list(results[0].get("readings") or {}):
        counted: Dict[Tuple[str, str], int] = {}
        for r in results:
            findings = r["findings"] if version is None else (r.get("readings") or {}).get(version, {}).get("findings")
            for key, verdict in ((findings or {}).get("parts") or {}).items():
                for job in verdict.get("own", []):
                    counted[(key, job)] = counted.get((key, job), 0) + 1
                for job in verdict.get("elsewhere", []):
                    counted[(key, f"[{job}]")] = counted.get((key, f"[{job}]"), 0) + 1
        out.append(f"  {'as measured' if version is None else 'reading ' + version}:")
        for (key, job), many in sorted(counted.items(), key=lambda kv: (-kv[1], kv[0])):
            out.append(f"    {key:32s} {job:22s} {many} of {len(results)}")
    return out


def write(result: Dict[str, Any], out: Path = OUT) -> List[Path]:
    """``lesions.json`` and its heatmap, light and dark, into ``out``."""
    from brain.eval.lesions import jsonable

    out.mkdir(parents=True, exist_ok=True)
    path = out / "lesions.json"
    text = json.dumps(jsonable(result), indent=1) + "\n"
    path.write_text(text, encoding="utf-8")
    written = [path]
    data = json.loads(text)
    for theme in ("light", "dark"):
        svg = out / f"lesions-{theme}.svg"
        svg.write_text(draw(data, theme), encoding="utf-8")
        written.append(svg)
    return written


# ------------------------------------------------------------------ the picture
def draw(data: Dict[str, Any], theme: str) -> str:
    """The heatmap of the matrix: a row per part, a column per probe, each cell the deficit
    (the share of the intact brain's above-chance score lost; outlined where q < 0.05), each
    probe's home marked, and each part's verdict at the end of its row. Drawn from the JSON."""
    import brain_map_draw as bd

    probes = [n for n, p in data["probes"].items() if not p.get("missing")]
    parts = list(data["matrix"])
    findings = data["findings"]["parts"]
    left, top, cell_w, cell_h, verdict_w = 230, 150, 62, 26, 300
    width = int(left + cell_w * len(probes) + verdict_w + 30)
    # Below the matrix: the probes still waiting for their part, those not measured, and the
    # double dissociations, each wrapped to the picture's width.
    footer: List[Tuple[str, bool]] = []
    waiting = data.get("waiting") or {}
    if waiting:
        footer += [(line, False) for line in bd.wrap(
            "Waiting for their part: " + "; ".join(f"{n} ({' / '.join(w['waits_for'][:2])})"
                                                   for n, w in waiting.items()), width - 48, 11.5)]
    for name, p in data["probes"].items():
        if p.get("missing"):
            footer += [(line, False) for line in bd.wrap(f"{name}: not measured, {p['missing']}", width - 48, 11.5)]
    dds = data["findings"].get("double_dissociations") or []
    if dds:
        footer += [(line, True) for line in bd.wrap(
            f"Double dissociations ({len(dds)}): " + "; ".join(
                f"{d['parts'][0]} / {d['parts'][1]} on {d['jobs'][0]} / {d['jobs'][1]}" for d in dds),
            width - 48, 11.5)]
    height = int(top + cell_h * len(parts) + 40 + 18 * len(footer) + 20)
    svg = bd.Svg(width, height, theme, "Lesions: which part does which job",
                 "A row per part of the brain's map, a column per probe; each cell the share of the intact "
                 "brain's above-chance score its lesion costs.")
    svg.card()
    t = svg.t
    svg.text(24, 36, "Lesions: which part of the brain does which job", 18, weight=700)
    brain = data.get("brain") or {}
    svg.text(24, 58, f"A tiny brain ({brain.get('parameters', 0):,} parameters, {brain.get('rounds', 0)} rounds "
                     f"of life, film, books and speech), every part silenced in turn.", 12, fill=t["ink2"])
    svg.text(24, 76, "Each cell: the share of what the intact brain did above chance that the lesion costs "
                     "(1 = back to chance). Outlined: q < 0.05. ▲ the part the map says does the job.",
             12, fill=t["ink2"])
    for j, name in enumerate(probes):
        x = left + cell_w * j + cell_w / 2
        probe = data["probes"][name]
        flag = "" if probe.get("above_chance") else " (at chance)"
        # A name wider than its column breaks at its underscores onto two lines, so it never runs
        # into its neighbour's (learning_stability beside learning).
        lines = [name]
        if bd.tw(name, 11.5, bold=True) > cell_w - 4 and "_" in name:
            head, _, tail = name.rpartition("_")
            lines = [head + "_", tail]
        for k, line in enumerate(lines):
            svg.text(x, top - 30 - 12 * (len(lines) - 1 - k), line, 11.5, weight=700, anchor="middle")
        svg.text(x, top - 14, f"{probe['intact']:.2f}/{probe['chance']:.2f}" if probe.get("intact") is not None
                 else "", 9.5, fill=t["ink2"], anchor="middle")
        if flag:
            svg.text(x, top - 44 - 12 * (len(lines) - 1), "at chance", 9, fill=svg.hue("red"), anchor="middle")
    for i, key in enumerate(parts):
        y = top + cell_h * i
        part = data["parts"][key]
        svg.text(left - 10, y + cell_h * 0.66, bd.fit(part["title"] if part["title"] != key else key, left - 30, 12),
                 12, anchor="end")
        row = data["matrix"][key]
        for j, name in enumerate(probes):
            x = left + cell_w * j
            cell = row.get(name) or {}
            deficit = cell.get("deficit")
            home = key in data["probes"][name]["homes"]
            ink = t["ink"]
            if deficit is None:
                svg.rect(x + 1, y + 1, cell_w - 2, cell_h - 2, r=3, fill=t["band"], stroke=t["stroke"],
                         sw=0.8, layer="back")
                svg.text(x + cell_w / 2, y + cell_h * 0.66, "—", 10, fill=t["ink2"], anchor="middle")
            else:
                share = max(0.0, min(1.0, float(deficit)))
                hue = svg.hue("red" if deficit >= 0 else "blue")
                svg.rect(x + 1, y + 1, cell_w - 2, cell_h - 2, r=3, fill=hue,
                         opacity=0.08 + 0.85 * share if deficit >= 0 else 0.25, layer="back")
                if cell.get("q") is not None and cell["q"] < data["thresholds"]["alpha"]:
                    svg.rect(x + 1.5, y + 1.5, cell_w - 3, cell_h - 3, r=3, stroke=t["ink"], sw=1.4,
                             layer="boxes")
                ink = "#ffffff" if share > 0.55 else t["ink"]
                svg.text(x + cell_w / 2, y + cell_h * 0.66, f"{deficit:.2f}", 10.5, fill=ink, anchor="middle")
            if home:
                svg.text(x + 9, y + cell_h * 0.66, "▲", 8, fill=ink if deficit is not None else t["ink"],
                         anchor="middle")
        verdict = findings.get(key, {})
        words = verdict.get("verdict", "")
        detail = verdict.get("own") or verdict.get("elsewhere") or verdict.get("hits") or []
        text = words + (f": {', '.join(detail)}" if detail else "")
        svg.text(left + cell_w * len(probes) + 12, y + cell_h * 0.66, bd.fit(text, verdict_w - 10, 11), 11,
                 fill=t["ink2"] if words in ("no deficit",) else t["ink"])
    y = top + cell_h * len(parts) + 30
    for line, ink in footer:
        svg.text(24, y, line, 11.5, fill=t["ink"] if ink else t["ink2"])
        y += 18
    return svg.render()


def main(argv: Optional[Sequence[str]] = None) -> int:
    """The command line: train or reuse, measure, write the JSON and the picture, print it."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", type=Path, default=Path(os.environ.get("HBP_LESION_CACHE", "")
                                                           or Path.home() / ".cache" / "hbp-lesions"))
    parser.add_argument("--rounds", type=int, default=ROUNDS)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--quick", action="store_true", help="fewer draws and smaller measures")
    parser.add_argument("--no-measures", action="store_true", help="the matrix only")
    parser.add_argument("--draw-only", action="store_true", help="redraw the pictures from the JSON in --out")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=None,
                        help="train the brain from this seed (a cache holding another seed's brain is "
                             "trained over); without it the cache's brain is measured whatever its seed")
    parser.add_argument("--summarize", type=Path, nargs="+", default=None, metavar="OUT",
                        help="print several studies' matrices side by side (each OUT holding a lesions.json)")
    args = parser.parse_args(argv)
    torch.set_num_threads(max(1, args.threads))
    if args.summarize:
        results = [json.loads((folder / "lesions.json").read_text()) for folder in args.summarize]
        for line in seeds(results):
            print(line)
        return 0
    os.environ.setdefault("HBP_DAY_ARCHIVE_DIR", str(args.cache / "day-frames"))
    os.environ.setdefault("HBP_DISK_FLOOR_GB", "0")
    if args.draw_only:
        data = json.loads((args.out / "lesions.json").read_text())
        for theme in ("light", "dark"):
            (args.out / f"lesions-{theme}.svg").write_text(draw(data, theme), encoding="utf-8")
        return 0
    from brain.eval.lesions import lines

    result = study(args.cache, args.rounds, quick=args.quick, measures=not args.no_measures, seed=args.seed)
    for line in lines(result):
        print(line)
    for row in (result.get("experiment") or {}).get("rows", []):
        mark = {True: "pass", False: "FAIL", None: "    "}[row.get("passed")]
        print(f"{mark}  {row['measure']:10s} {row['lesion']:20s} expected {row.get('expected') or '-':8s} "
              f"observed {row['observed']}")
    for path in write(result, args.out):
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
