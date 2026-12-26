"""Does learning by day help? A tiny brain's days in the practice house, with day learning and without.

    OMP_NUM_THREADS=1 nice -n 10 python scripts/day_learning_study.py              # docs/img/day-learning.json
    python scripts/day_learning_study.py --seeds 3 --days 3 --ticks 240 --infancy 30

For each seed a tiny brain (the lesion study's sizes, ``scripts/lesion_study.py``'s ``tiny_config``,
with a forward-model block in its cerebellum as ``small-donor`` has) grows up a little in the
practice house: ``--infancy`` steps of the accelerated life (``brain/embodiment/life.py``: four
social rooms and two kitchens, the caregiver guiding). That brain is the start of every arm:

* ``off``: no day learning (the life before it);
* ``on``: day learning as the life has it (``brain/day_learning.py``'s ``DaySettings()``);
* ``on, lr x10``: the same with a learning rate ten times larger (1e-4; the night's is 1.5e-4),
  to tell "it does not help" from "it is too small to show in a day this short" (a day here is
  30 steps; a day of the life is tens of thousands).

Each arm lives ``--days`` days. A **day** is ``--ticks`` ticks in a fake room of its own (rendered,
the person talking and moving, hunger rising; the caregiver guiding half the time) through the live
session, as ``live_in_world.py`` ticks it, its ticks recorded for the night. A **night** checks the
day's delta (``DayLearner.night``: kept or dropped, on the day's held-out moments) and then relives
the day (``trainer.step("world", ...)`` over its recorded stretches, as the night's relive does).
Every arm of a seed meets the same rooms, the same draws.

**Measured**: during each day, the next-moment prediction error (each moment's own
``prediction_error``, before any step learned from it) and the critic's error (smooth L1 of
dopamine's error), over the whole day and its last third; after each night, the lesion study's
``predict`` probe (``brain/eval/lesion_probes.py``: R² of the cerebellum's prediction against the
mean, on a lived day of eight beings that is the same for every arm). The differences are paired
by seed and day (on less off), with their mean, spread and how many were below zero.

CPU only; a tiny brain says whether the mechanism moves these measures at all, not what it does
to a grown brain.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT, ROOT / "scripts", ROOT / "tests"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

OUT = ROOT / "docs" / "img" / "day-learning.json"
#: The arms: a name, and the day learning's settings (None: none).
ARMS = (("off", None), ("on", {}), ("on, lr x10", {"lr": 1.0e-4}))


def _config():
    """The study's tiny brain."""
    from lesion_study import tiny_config

    return tiny_config(cerebellum_layers=1)


def grow(cfg, seed: int, steps: int, log: Callable[[str], None]):
    """A trainer whose tiny brain lived ``steps`` steps of the accelerated life in the practice
    house (every gate open)."""
    from brain.brain import Brain
    from brain.curriculum import Curriculum
    from brain.embodiment.fake_world import FakeWorld
    from brain.embodiment.life import Life
    from brain.training import LifespanTrainer

    torch.manual_seed(seed)
    trainer = LifespanTrainer(Brain(cfg), cfg, torch.device("cpu"), total_steps=10_000, curriculum=Curriculum(cfg))
    trainer.curriculum.experience_seconds = cfg.target_experience_seconds * 0.9
    worlds = [FakeWorld(seed=100 * seed + i, render=True, chatter=0.3, person_moves=0.2, social=True,
                        hunger_rate=0.004) for i in range(4)]
    worlds += [FakeWorld.feeding(seed=100 * seed + 10 + i, render=True) for i in range(2)]
    life = Life(trainer, worlds, guidance=0.5, seed=seed)
    began = time.time()
    for index in range(steps):
        metrics = life.step()
        if (index + 1) % 10 == 0:
            log(f"    infancy {index + 1}/{steps}  {time.time() - began:4.0f}s  loss {metrics.get('loss', math.nan):.3f}")
    return trainer


def trainer_from(cfg, path: Path):
    """A trainer with the grown brain saved at ``path``."""
    from brain.brain import Brain
    from brain.curriculum import Curriculum
    from brain.training import LifespanTrainer

    torch.manual_seed(0)
    trainer = LifespanTrainer(Brain(cfg), cfg, torch.device("cpu"), total_steps=10_000, curriculum=Curriculum(cfg))
    trainer.load(path)
    trainer.curriculum.experience_seconds = cfg.target_experience_seconds * 0.9
    return trainer


def live_day(trainer, cfg, day, seed: int, index: int, ticks: int) -> Dict[str, Any]:
    """One day in a fake room of its own through the live session, as live_in_world.py ticks it,
    learning by day where ``day`` is a ``DayLearner``; its ticks recorded for the night. Returns the
    day's measures and the recorder."""
    from brain.embodiment import caregiver
    from brain.embodiment.fake_world import FakeWorld
    from brain.embodiment.life import Being, Recorder, decide, live_tick, sent_and_felt, stack
    from brain.embodiment.senses import INTEROCEPTION, Perceiver
    from brain.interface.continuity import Life as Carried
    from brain.interface.session import InteractionSession
    from brain.selfhood import empathy

    model = trainer.model.eval()
    session = InteractionSession(model, cfg, torch.device("cpu"), ear_backend="learned",
                                 life=Carried(narrative=trainer.narrative, target=trainer.target))
    session.day = day
    world = FakeWorld(seed=10_000 * seed + index, render=True, chatter=0.3, person_moves=0.2, social=True,
                      hunger_rate=0.004)
    being = Being("kit", world, perceiver=Perceiver(cfg.scene_objects))
    being.join()
    recorder = Recorder(cfg, session.tokenizer.pad_id, "kit", spill=None, archive=None)
    rng = random.Random(10_000 * seed + index)
    torch.manual_seed(10_000 * seed + index)
    errors, critic = [], []
    for _ in range(ticks):
        moment = being.perceive(cfg)
        tensors = stack([moment], session.tokenizer, cfg)
        tensors.update(empathy.stack([moment], [being], session.tokenizer, cfg))
        session.world = tensors
        session.world_body = dict(zip(INTEROCEPTION, moment.interoception))
        if being.views:
            session.see((being.views[-1].permute(1, 2, 0).clamp(0, 1) * 255).byte().numpy())
        outputs = session.perceive(moment.heard_text)
        error = outputs.get("prediction_error")
        errors.append(float(error.float().mean()) if error is not None else math.nan)
        rpe = outputs.get("dopamine_rpe")
        critic.append(float(F.smooth_l1_loss(rpe.float(), torch.zeros_like(rpe.float()))) if rpe is not None
                      else math.nan)
        actions, chosen = decide(model, outputs, [moment], session.tokenizer, greedy=False, say_max=12)
        led = caregiver.guide(being.observation, rng=rng)
        guided = led is not None and rng.random() < 0.5
        sent = led if guided else actions[0]
        feel = sent_and_felt(model, outputs, [moment], [sent])
        record = live_tick(being, moment, sent, {k: v[0] for k, v in chosen.items()}, led=led, guided=guided)
        feel([being], [record])
        recorder.add(record, {k: v[0] for k, v in tensors.items()}, session.tokenizer.encode(moment.heard_text),
                     frame=being.views[-1] if being.views else None)
    seen = [e for e in errors if not math.isnan(e)]
    felt = [c for c in critic if not math.isnan(c)]
    third = max(len(seen) // 3, 1)
    return {"prediction_error": _mean(seen), "prediction_error_last_third": _mean(seen[-third:]),
            "critic_error": _mean(felt), "critic_error_last_third": _mean(felt[-max(len(felt) // 3, 1):]),
            "moments": len(seen), "steps": day.steps if day is not None else 0,
            "delta": day.size() if day is not None else None, "recorder": recorder}


def night(trainer, day, recorder) -> Dict[str, Any]:
    """The night: the day's delta checked (kept or dropped), then the day relived."""
    out: Dict[str, Any] = {}
    if day is not None:
        decision = day.night()
        out["kept"], out["dropped"] = decision["report"]["kept"], decision["report"]["dropped"]
        out["held_out"] = decision["report"]["errors"]
    losses = []
    for batch in recorder.batches(rows=4):
        losses.append(float(trainer.step("world", batch).get("loss", math.nan)))
    recorder.clear()
    out["relived_steps"] = len(losses)
    if day is not None:
        day.morning(saved=True)
    return out


def predict_probe(trainer, cfg) -> float:
    """The lesion study's ``predict`` probe on the brain as it is: its mean R²."""
    from brain.eval.lesion_probes import BY_NAME, Bench

    bench = Bench(trainer.model, cfg, trainer.narrative, seed=0, target=trainer.target)
    result = bench.score(BY_NAME["predict"])
    return _mean(result.get("values") or [])


def _mean(values: Sequence[float]) -> float:
    values = [float(v) for v in values if not math.isnan(float(v))]
    return sum(values) / len(values) if values else math.nan


def _spread(values: Sequence[float]) -> float:
    values = [float(v) for v in values if not math.isnan(float(v))]
    if len(values) < 2:
        return math.nan
    mean = sum(values) / len(values)
    return math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1))


def study(seeds: int = 3, days: int = 3, ticks: int = 240, infancy: int = 30,
          log: Callable[[str], None] = print, first: int = 0) -> Dict[str, Any]:
    """The whole study: each seed's grown brain (seeds ``first`` .. ``first + seeds - 1``), each
    arm's days and nights, and the paired differences."""
    from brain.day_learning import DayLearner, DaySettings

    cfg = _config()
    runs: List[Dict[str, Any]] = []
    began = time.time()
    with tempfile.TemporaryDirectory(prefix="day-learning-") as folder:
        for seed in range(first, first + seeds):
            log(f"seed {seed}: growing up ({infancy} steps)")
            grown = grow(cfg, seed, infancy, log)
            path = Path(folder) / f"grown-{seed}.pt"
            grown.save(path, keep=1)
            start = predict_probe(grown, cfg)
            del grown
            for arm, settings in ARMS:
                trainer = trainer_from(cfg, path)
                day = None if settings is None else DayLearner(trainer.model, DaySettings(**settings),
                                                               log=lambda line: None)
                record = {"seed": seed, "arm": arm, "predict_start": start, "days": []}
                for index in range(days):
                    lived = live_day(trainer, cfg, day, seed, index, ticks)
                    slept = night(trainer, day, lived.pop("recorder"))
                    lived.update(slept, predict=predict_probe(trainer, cfg))
                    record["days"].append(lived)
                    log(f"  seed {seed} {arm:<11} day {index + 1}: prediction error {lived['prediction_error']:.4f} "
                        f"(last third {lived['prediction_error_last_third']:.4f}), critic {lived['critic_error']:.5f}, "
                        f"predict R² {lived['predict']:+.4f}, steps {lived['steps']}"
                        + (f", kept {slept['kept']} dropped {slept['dropped']}" if day is not None else "")
                        + f"  [{time.time() - began:.0f}s]")
                runs.append(record)
    return {"settings": {"seeds": seeds, "first_seed": first, "days": days, "ticks": ticks, "infancy": infancy,
                         "arms": [{"arm": a, "settings": s} for a, s in ARMS],
                         "day_learning": _defaults()},
            "runs": runs, "differences": differences(runs), "seconds": round(time.time() - began, 1)}


def _defaults() -> Dict[str, Any]:
    from dataclasses import asdict

    from brain.day_learning import DaySettings

    return {k: v for k, v in asdict(DaySettings()).items() if not isinstance(v, tuple)}


MEASURES = ("prediction_error", "prediction_error_last_third", "critic_error", "critic_error_last_third", "predict")


def differences(runs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Each day-learning arm less ``off``, paired by seed and day: per measure, the mean, the spread
    (sd), how many pairs, how many were below zero, and the mean of ``off`` itself."""
    by = {(r["seed"], r["arm"]): r for r in runs}
    out: Dict[str, Any] = {}
    for arm, settings in ARMS:
        if settings is None:
            continue
        mine: Dict[str, Any] = {}
        for measure in MEASURES:
            pairs, base = [], []
            for (seed, name), run in by.items():
                if name != arm or (seed, "off") not in by:
                    continue
                for ours, theirs in zip(run["days"], by[(seed, "off")]["days"]):
                    a, b = ours.get(measure), theirs.get(measure)
                    if a is not None and b is not None and not (math.isnan(a) or math.isnan(b)):
                        pairs.append(a - b)
                        base.append(b)
            mine[measure] = {"mean": _mean(pairs), "sd": _spread(pairs), "pairs": len(pairs),
                             "below_zero": sum(1 for p in pairs if p < 0), "off_mean": _mean(base),
                             "relative": _mean(pairs) / _mean(base) if base and _mean(base) else math.nan}
        out[arm] = mine
    return out


def report(result: Dict[str, Any]) -> List[str]:
    """The paired differences in words."""
    lines = []
    for arm, measures in result["differences"].items():
        lines.append(f"{arm} less off (paired by seed and day):")
        for measure, d in measures.items():
            lines.append(f"  {measure:<30} {d['mean']:+.5f} (sd {d['sd']:.5f}; {d['below_zero']}/{d['pairs']} below "
                         f"zero; off's mean {d['off_mean']:.5f}, {d['relative']:+.1%})")
    return lines


def _clean(value):
    """``value`` JSON-ready (NaN as null)."""
    if isinstance(value, float):
        return None if math.isnan(value) else round(value, 6)
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return value


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the study and write it (``--out``)."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--days", type=int, default=3)
    parser.add_argument("--ticks", type=int, default=240)
    parser.add_argument("--infancy", type=int, default=30)
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--merge", type=Path, action="append", default=[],
                        help="an earlier run's JSON whose runs are joined to this one's (other seeds)")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    result = study(args.seeds, args.days, args.ticks, args.infancy, first=args.first_seed)
    for earlier in args.merge:
        joined = json.loads(earlier.read_text())
        result["runs"] = joined["runs"] + result["runs"]
        result["settings"]["seeds"] += int(joined["settings"]["seeds"])
        result["settings"]["first_seed"] = min(result["settings"]["first_seed"],
                                               int(joined["settings"].get("first_seed", 0)))
    result["differences"] = differences(result["runs"])
    for line in report(result):
        print(line)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(_clean(result), indent=1) + "\n")
    print(f"written: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
