"""The batteries the night's survey of its weaknesses reads beside its questions.

``brain/agency/improve.py`` surveys every domain it can be quizzed on and aims at the
weakest; :func:`register_probe` there is where other measures join that survey. Two do,
each only where the brain has what it measures, and each keeping to the survey's deadline
the way the survey does, looking at it before every item (``brain/eval/improvement.py``):

``body:mirror_mark``  its body (a brain made with the scene modality): the mirror mark test
                      of ``brain/eval/embodied.py`` in held-out fake rooms, one paired item
                      per room seed: 1 when it touched the mark it saw in the mirror and in
                      neither control (the mirror covered, the mark invisible), 0 when it
                      touched only in a control, 0.5 otherwise. Chance is what a policy blind
                      to the mirror scores, touching as often as this one did
                      (``mirror_blind_chance``): 0.5 when it always or never touches, less
                      in between (0.375 when it touches half the time), since a control
                      then catches a touch twice as often as the mirror does.
``memory:who_said``   its life memory (one beside its mind state: ``<state dir>/memory``):
                      the memory battery's attribution measure (``brain/eval/memory.py``) on
                      a simulated life written through the same hooks, one item per
                      statement: did "who said the ball is in the box?" name who said it?
                      Chance one in three (three people say something about each thing).

Neither is a family of questions, so a weakness there is not practised, tuned on or
answered with a helper: the one means that applies is a change to its own code, through
the gate (``improve.MEANS``: ``code``), measured again from the next start on the same
items. This module is under ``brain/eval/``, which the gate will not let it change.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from .improvement import Score

BODY = "body:mirror_mark"
MEMORY = "memory:who_said"
#: Items each probe plans (fewer if its deadline comes first, or a limit says so).
BODY_ITEMS = 8
MEMORY_ITEMS = 12


def mirror_blind_chance(rate: float) -> float:
    """The mirror mark item's expected score (1 for a touch with the mirror alone, 0 for one
    in a control alone, 0.5 otherwise) for a policy blind to the mirror that touches in any
    episode with probability ``rate``: P(mirror, no control) + 0.5 P(both or neither), the
    control being either of two episodes. 0.5 at a rate of 0 or 1; 0.375 at 0.5."""
    rate = min(max(float(rate), 0.0), 1.0)
    control = 1.0 - (1.0 - rate) ** 2
    return rate * (1.0 - control) + 0.5 * (rate * control + (1.0 - rate) * (1.0 - control))


def _due(deadline: Optional[float]) -> bool:
    return deadline is not None and time.monotonic() >= deadline


def body_probe(ctx, deadline: Optional[float] = None, limit: Optional[int] = None,
               items: int = BODY_ITEMS, ticks: int = 30) -> Optional[Score]:
    """The mirror mark test as paired items, on the night's brain; None for a brain with no
    body (made without the scene modality), or none scored before the deadline."""
    from .embodied import HELD_OUT_SEED, available, mark_test

    trainer = getattr(ctx, "trainer", None)
    model = getattr(trainer, "model", None)
    if model is None or not available(model):
        return None
    from ..embodiment.life import Actor

    planned = items if limit is None else max(min(int(limit), items), 0)
    age = float(getattr(getattr(trainer, "curriculum", None), "age_years", 0.0) or 0.0)
    was_training = model.training
    outcomes: List[float] = []
    keys: List[str] = []
    touched = 0                                   # episodes it touched in, of three per item
    try:
        actor = Actor(model, trainer.cfg, age_years=age)
        for i in range(planned):
            if _due(deadline):
                break
            counts = mark_test(actor, episodes=1, ticks=ticks, seed=HELD_OUT_SEED + i).counts
            seen = counts["mirror"][0] > 0
            control = counts["covered"][0] > 0 or counts["invisible"][0] > 0
            touched += int(seen) + int(counts["covered"][0] > 0) + int(counts["invisible"][0] > 0)
            outcomes.append(1.0 if seen and not control else 0.0 if control and not seen else 0.5)
            keys.append(f"mark:{i}")
    finally:
        model.train(was_training)
    if not outcomes:
        return None
    chance = mirror_blind_chance(touched / (3 * len(outcomes)))
    return Score(BODY, sum(outcomes) / len(outcomes), chance, len(outcomes), True, outcomes, items=keys,
                 note="the mirror mark test, against the covered mirror and the invisible mark (chance: a "
                      "policy blind to the mirror touching as often)")


def has_life_memory(state) -> bool:
    """Whether a life memory lives beside this mind state (``recollection.beside``)."""
    return state is not None and (Path(state).parent / "memory").is_dir()


def memory_probe(ctx, deadline: Optional[float] = None, limit: Optional[int] = None,
                 seed: Optional[int] = None, items: int = MEMORY_ITEMS) -> Optional[Score]:
    """Who said what, on a simulated life, by the being's own memory code; None for a being
    with no life memory, or none scored before the deadline. ``seed``: the survey's (the
    same seed, the same life and the same statements, so before and after pair)."""
    from .memory import attribution

    if not has_life_memory(getattr(ctx, "state", None)):
        return None
    planned = items if limit is None else max(min(int(limit), items), 0)
    objects = max(-(-planned // 3), 1)                 # three statements about each thing
    seed = int(getattr(ctx, "seed", 0) if seed is None else seed)
    result = attribution(objects=objects, per_day=150, seed=seed % 100_000 + 1, deadline=deadline,
                         limit=planned)
    outcomes = [float(v) for v in result.get("outcomes") or []]
    if not outcomes:
        return None
    chance = 1.0 / max(int(result.get("speakers") or 3), 1)
    return Score(MEMORY, sum(outcomes) / len(outcomes), chance, len(outcomes), True, outcomes,
                 items=[f"said:{i}" for i in range(len(outcomes))],
                 note="who said it, recalled from a simulated life by its memory code")


#: domain -> (probe, its planned items, the means that apply).
STANDARD: Dict[str, Tuple[Callable[..., Optional[Score]], int, Tuple[str, ...]]] = {
    BODY: (body_probe, BODY_ITEMS, ("code",)),
    MEMORY: (memory_probe, MEMORY_ITEMS, ("code",)),
}
