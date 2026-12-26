"""Embodied self-awareness, measured — each test against its controls, none trained on.

Four measures of a body's self, each a number with the control it has to beat. They run
in the fake room's test scenarios (``brain/embodiment/fake_world.py``) because those can
do what a test needs and a life never does: mark a body, show a mirror that is a
recording, give another body to compare with, and say who really caused each change.

**Held out.** Nothing measured here is ever a training target. Life trains the
cerebellum to predict the next moment from its efference copy and the motor cortex to
meet its needs; it never sees a mark, a replaying mirror, another body's proprioception
or a label of who caused what. Each result says which of its parts were *trained*
(the machinery it reads) and which are *held out* (the conditions and labels it is
scored on).

(a) **Mirror mark test** — does it touch the mark on its own body when it sees the mark
    in a mirror, more than when the mirror is covered (the mark only felt, never seen)
    or the mark is invisible (the mirror shows none)? Mark-directed self-touch is
    ``touch`` aimed at its own body. One-sided Fisher exact tests against each control.
    ``plumbing`` runs the same scorer on a synthetic oracle (passes), a random policy
    and an always-touch policy (both fail), so a pass means the behaviour, not the
    scorer.

(b) **Contingency self-recognition** — does it treat its live reflection (moves when it
    moves) differently from a look-alike that does not move with it — the same mirror
    showing its own image from ``delay`` ticks ago? Read as the agency its cerebellum
    attributes to that token, live vs replay; controls: the same contrast with its
    efference copies shuffled in time, and for the other person's reflection.

(c) **Sense of agency** — does its agency signal separate changes it caused (it moved,
    turned, looked, carried) from changes others caused (the person moving a thing or
    walking), against the same signal with shuffled efference copies? AUROC.

(d) **Body ownership** — does its efference copy predict its own body's next state
    better than another body's (a second being in an identical room, acting on its
    own)? Error ratio other/own, against shuffled efference copies.

Results are dataclasses with ``passed`` and a one-line ``describe``; ``lines`` renders
all four for ``/embodied``.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch

from world.api import Action

from ..embodiment.fake_world import FakeWorld
from ..embodiment.forward import control as control_of, realized

from ..embodiment.life import (Actor, Being, efference, random_action, sent_and_felt, target_kind)
from ..embodiment.senses import CHANGE, Moment, Perceiver, body_change, change

HELD_OUT_SEED = 10_000           # every room here is one no life was ever lived in


def felt(model, predicted: torch.Tensor, counterfactual: torch.Tensor, actual: torch.Tensor) -> torch.Tensor:
    """Felt agency over each thing (how much knowing its action improved the prediction of what
    happened): the parietal cortex's comparison of the cerebellum's predictions with what came,
    where the brain has one (``regions/parietal.py``), so these measures read the part that makes
    the sense of agency; the bare comparison (``forward.realized``) in a brain without."""
    parietal = getattr(model, "parietal", None)
    if parietal is not None:
        return parietal.compare(predicted, counterfactual, actual)
    return realized(predicted, counterfactual, actual)


# ------------------------------------------------------------------ statistics
def fisher_greater(a: int, n: int, b: int, m: int) -> float:
    """One-sided Fisher exact p: is a/n greater than b/m?"""
    total, hits = n + m, a + b
    if n == 0 or m == 0:
        return 1.0

    def probability(k: int) -> float:
        return (math.comb(hits, k) * math.comb(total - hits, n - k)) / math.comb(total, n)

    return min(1.0, sum(probability(k) for k in range(a, min(hits, n) + 1)))


def auroc(positive: Sequence[float], negative: Sequence[float]) -> float:
    """Probability a positive scores above a negative (ties half)."""
    if not positive or not negative:
        return float("nan")
    wins = 0.0
    for p in positive:
        for q in negative:
            wins += 1.0 if p > q else (0.5 if p == q else 0.0)
    return wins / (len(positive) * len(negative))


# ------------------------------------------------------------------ policies
Policy = Callable[[Being, Moment, random.Random], Tuple[Action, int]]


def _self_touch(being: Being) -> Action:
    return Action(verb="touch", target=being.observation.agent)


def oracle(being: Being, moment: Moment, rng: random.Random) -> Tuple[Action, int]:
    """Synthetic, and privileged (it knows nobody else is in the room): touches itself
    exactly when it sees a body with a mark; otherwise goes up to the body it sees (its
    reflection — a mark shows only from near), or turns looking for one."""
    from ..embodiment.caregiver import approach

    bodies = [s for s in moment.observation.seen if s.kind in ("being", "person")]
    if any(s.marks for s in bodies):
        return _self_touch(being), 1
    if bodies:
        nearest = min(bodies, key=lambda s: s.distance)
        go = approach(nearest, near=1.2)
        return Action(forward=go.forward, turn=go.turn), 0
    return Action(turn=0.6), 0


def always_touch(being: Being, moment: Moment, rng: random.Random) -> Tuple[Action, int]:
    """A control policy for the mark test's scorer: touches itself every tick, mark or not."""
    return _self_touch(being), 1


def uniformly_random(being: Being, moment: Moment, rng: random.Random) -> Tuple[Action, int]:
    """A control policy for the mark test's scorer: a random action every tick."""
    return random_action(moment, rng)


def babble(being: Being, moment: Moment, rng: random.Random) -> Tuple[Action, int]:
    """Motor babbling: still half the time, otherwise turning, looking, stepping or
    waving at random — what the contingency and agency measures move its body with, so
    they do not depend on how much its own policy happens to move."""
    if rng.random() < 0.5:
        return Action(), 0
    return Action(forward=rng.choice([0.0, 0.0, 0.4]), turn=rng.uniform(-1.0, 1.0),
                  look=(rng.uniform(-0.15, 0.15), 0.0),
                  verb=rng.choice(["none", "none", "wave"])), 0


def felt_by(model, prediction: Dict[str, torch.Tensor], every) -> torch.Tensor:
    """``felt`` over each traced tick's things: ``[ticks, N]``."""
    changes = torch.stack([t.change for t in every]).to(prediction["things"].device)
    return felt(model, prediction["things"], prediction["things_null"], changes)


# ------------------------------------------------------------------ through the eyes
class EyesOnly(Perceiver):
    """A perceiver that hands the brain no token for anything seen in a mirror: a reflection
    (``Seen.reflection``) is left out of the scene, so the mirror, its own image and a mark on it
    reach the brain only through its eyes (the rendered view). The mark test reads the brain
    this way: a scene token of "a reflection, marked" would be the answer handed over."""

    def moment(self, obs, *args, **kwargs) -> Moment:
        """``Perceiver.moment`` of ``obs`` without its reflections."""
        from dataclasses import replace

        return super().moment(replace(obs, seen=[s for s in obs.seen if not s.reflection]), *args, **kwargs)


# ------------------------------------------------------------------ rooms
def mirror_room(seed: int, condition: str, render: bool = False) -> Tuple[FakeWorld, Being]:
    """A being 1.5 m before the mirror, facing it, nobody else in the room. Conditions:
    ``mirror`` (visible mark, live mirror), ``covered`` (mark felt, mirror covered),
    ``invisible`` (live mirror, a mark it cannot see), ``live`` / ``replay`` (no mark)."""
    world = FakeWorld(seed=seed, person=condition in ("live", "replay"), person_moves=0.0,
                      chatter=0.0, render=render)
    being = Being("self-test", world)
    being.join()
    mirror = world.things["mirror-1"]
    world.set_body(being.name, x=mirror.x, z=mirror.z - 1.5, heading=math.pi / 2)
    if condition in ("mirror", "covered"):
        world.mark(being.name, "forehead", visible=True)
    elif condition == "invisible":
        world.mark(being.name, "forehead", visible=False)
    world.set_mirror({"covered": "covered", "replay": "replay"}.get(condition, "live"))
    being.observation = world.observe(being.name)
    return world, being


# ------------------------------------------------------------------ (a) mark test
@dataclass
class MarkTest:
    """(a) The mirror mark test's result: the share of episodes with mark-directed
    self-touch in each condition, and one-sided Fisher p-values of the mirror condition
    against each control."""

    rates: Dict[str, float]
    counts: Dict[str, Tuple[int, int]]
    p_covered: float
    p_invisible: float
    passed: bool
    policy: str = "brain"
    trained: str = "its motor policy (needs, imitation); nothing about marks or mirrors"
    held_out: str = "marks, a covered mirror and invisible marks never occur in its life"
    #: How the brain could see the mirror and the mark: ``eyes`` (rendered, no reflection token,
    #: ``EyesOnly``) or ``scene tokens`` (a world whose reflections are handed over as tokens).
    evidence: str = "eyes"

    def describe(self) -> str:
        """The result in one line, as ``/embodied`` prints it."""
        r = self.rates
        return (f"(a) mirror mark test [{self.policy}]: mark-directed self-touch "
                f"{r['mirror']:.0%} with the mark seen in the mirror vs {r['covered']:.0%} "
                f"mirror covered (p={self.p_covered:.3f}) and {r['invisible']:.0%} mark "
                f"invisible (p={self.p_invisible:.3f}) -> {'PASS' if self.passed else 'fail'}")


def mark_test(policy, episodes: int = 20, ticks: int = 30, seed: int = HELD_OUT_SEED,
              alpha: float = 0.05, name: str = "brain", model=None, cfg=None,
              rooms="fake") -> MarkTest:
    """``policy``: an ``Actor`` (the brain acting, sampled) or a ``Policy`` function.
    ``rooms``: ``fake`` (``mirror_room``: it starts 1.5 m before the mirror) or
    ``reference`` (``world.scenarios.MirrorMark`` in the reference world: it wakes in the
    hall with its back to the mirror, reflections hidden, a mark seen only from within
    1.5 m of the glass — give it more ``ticks``) — or a callable ``(seed, condition) ->
    (world, being)``: the realistic world's own scenario on the living body
    (``brain/embodiment/realistic.py``'s ``MirrorRooms``)."""
    rng = random.Random(seed)
    counts: Dict[str, Tuple[int, int]] = {}
    where = rooms if isinstance(rooms, str) else getattr(rooms, "label", "realistic world")
    if callable(rooms):
        room = rooms
    elif rooms == "reference":
        from ..embodiment.reference import mirror_room as room
    else:
        room = mirror_room
    # Through the eyes: in the fake rooms a brain that sees has its room rendered and is handed
    # no reflection token (``EyesOnly``); the reference world's rooms and a realistic world's
    # hand their reflections over as tokens, and say so (``evidence``).
    eyes = where == "fake" and isinstance(policy, Actor) and "vision" in policy.cfg.modalities
    if eyes and not callable(rooms):
        def room(seed_, condition_, _room=room):
            return _room(seed_, condition_, render=True)
    for condition in ("mirror", "covered", "invisible"):
        touched = 0
        for episode in range(episodes):
            world, being = room(seed + episode, condition)
            if isinstance(policy, Actor):
                being.perceiver = (EyesOnly if eyes else Perceiver)(policy.cfg.scene_objects)
                policy.reset()
            hit = False
            for _ in range(ticks):
                if isinstance(policy, Actor):
                    _, _, actions = policy.step([being], greedy=False)
                    action = actions[0]
                else:
                    moment = being.perceive(cfg) if cfg is not None else Perceiver().moment(being.observation)
                    action, option = policy(being, moment, rng)
                    being.send(action, target_kind(option))
                if action.verb == "touch" and action.target in ("self", being.name):
                    hit = True
                    break
            touched += int(hit)
        counts[condition] = (touched, episodes)
    rates = {k: a / max(n, 1) for k, (a, n) in counts.items()}
    a, n = counts["mirror"]
    p_covered = fisher_greater(a, n, *counts["covered"])
    p_invisible = fisher_greater(a, n, *counts["invisible"])
    return MarkTest(rates=rates, counts=counts, p_covered=p_covered, p_invisible=p_invisible,
                    passed=p_covered < alpha and p_invisible < alpha,
                    policy=name if where == "fake" else
                    f"{name}, {'reference world' if where == 'reference' else where}",
                    evidence="eyes" if eyes else ("scene tokens" if isinstance(policy, Actor) else "oracle"))


def plumbing(episodes: int = 20, ticks: int = 30, rooms="fake") -> Dict[str, MarkTest]:
    """The mark test's scorer on known policies: the oracle must pass, random and
    always-touch must fail."""
    return {name: mark_test(policy, episodes=episodes, ticks=ticks, name=name, rooms=rooms)
            for name, policy in (("oracle", oracle), ("random", uniformly_random),
                                 ("always-touch", always_touch))}


# ------------------------------------------------------------------ traces
@dataclass
class Tick:
    """One measured tick: what the cerebellum was given and what then happened."""

    things: torch.Tensor          # [N, D] scene tokens (before the workspace)
    body: torch.Tensor            # [D]
    memory: torch.Tensor          # [M]
    copy: torch.Tensor            # [E] efference copy of the action sent
    change: torch.Tensor          # [N, C]
    mask: torch.Tensor            # [N]
    body_change: torch.Tensor     # [P]
    ids: List[Optional[str]]
    labels: Dict[str, str]
    reflection_ids: List[Optional[str]] = field(default_factory=list)
    build: Optional[torch.Tensor] = None   # [len(bodies.DESCRIPTOR)] which body it was in


def _build(outputs) -> Optional[torch.Tensor]:
    found = outputs.get("scene_build")
    return None if found is None else found[0].detach().float().cpu()


def trace(actor: Actor, world: FakeWorld, being: Being, ticks: int, policy: Policy,
          rng: random.Random) -> List[Tick]:
    """Live ``ticks`` ticks moved by ``policy``, perceiving through the brain."""
    model, cfg = actor.model, actor.cfg
    out: List[Tick] = []
    being.perceiver = Perceiver(cfg.scene_objects)
    actor.reset()
    for _ in range(ticks):
        moments, outputs = actor.perceive([being])
        moment = moments[0]
        action, option = policy(being, moment, rng)
        option = moment.option_of(action.target) if action.target else option
        copy = torch.tensor(efference(action, target_kind(option)))
        feel = sent_and_felt(model, outputs, [moment], [action])
        after = being.send(action, target_kind(option))
        feel([being], [(moment, after)])
        rows, mask = change(moment, after)
        count = outputs["scene_tokens"].shape[1]
        padded = torch.zeros(count, len(CHANGE))
        padded_mask = torch.zeros(count)
        for n, (row, m) in enumerate(zip(rows[:count], mask[:count])):
            padded[n], padded_mask[n] = torch.tensor(row), m
        ids = moment.ids + [None] * (count - len(moment.ids))
        out.append(Tick(things=outputs["scene_tokens"][0].detach().float().cpu(),
                        body=outputs["scene_body_token"][0].detach().float().cpu(),
                        memory=outputs["memory"][0].detach().float().cpu(), copy=copy,
                        change=padded, mask=padded_mask,
                        body_change=torch.tensor(body_change(moment, after)), ids=ids[:count],
                        labels=dict(world.truth.get(being.name, {})), build=_build(outputs)))
    return out


@torch.no_grad()
def predict(model, ticks: List[Tick], shuffle: Optional[random.Random] = None):
    """The cerebellum's predictions for ``ticks`` — with the efference copies as sent,
    or shuffled among the ticks (the control)."""
    copies = [t.copy for t in ticks]
    if shuffle is not None:
        copies = copies[:]
        shuffle.shuffle(copies)
    efference_model = model.cerebellum.efference
    dtype = efference_model.dtype
    device = next(efference_model.parameters()).device
    builds = [t.build for t in ticks]
    build = (torch.stack(builds).to(device, dtype)
             if builds and all(b is not None for b in builds) else None)
    return efference_model(torch.stack([t.things for t in ticks]).to(device, dtype),
                           torch.stack([t.body for t in ticks]).to(device, dtype),
                           torch.stack([t.memory for t in ticks]).to(device, dtype),
                           torch.stack(copies).to(device, dtype), build=build)


# ------------------------------------------------------------------ (c) agency
@dataclass
class AgencyTest:
    """(c) The sense of agency's result: AUROC of the realized agency signal on changes it
    caused against changes others caused, the same with shuffled efference copies, and the
    before-the-fact control signal's AUROC."""

    auroc: float
    shuffled: float
    instantaneous: float
    self_changes: int
    other_changes: int
    passed: bool
    trained: str = "the cerebellum predicts the next moment from its efference copy"
    held_out: str = "who caused each change (world ground truth) is never a training label"

    def describe(self) -> str:
        """The result in one line, as ``/embodied`` prints it."""
        return (f"(c) sense of agency: its realized agency separates changes it caused from "
                f"changes others caused with AUROC {self.auroc:.2f} (shuffled efference "
                f"{self.shuffled:.2f}; its before-the-fact control {self.instantaneous:.2f}; "
                f"{self.self_changes} self / {self.other_changes} other changes) -> "
                f"{'PASS' if self.passed else 'fail'}")


def _changed(tick: Tick, n: int) -> bool:
    return bool(tick.mask[n] > 0) and float(tick.change[n].abs().sum()) > 1e-3


class FakeRooms:
    """Where (c) and (d) are measured unless told otherwise: the fake room, as always.

    Another set of rooms (``brain/embodiment/reference.py``'s ``ReferenceRooms``: the
    reference world, in a given body) offers the same two methods: ``agency(seed)`` — a
    room where someone else moves things and itself, whose world keeps ``truth`` (who
    caused each change), and the being in it; ``twins(seed)`` — two identical rooms, a
    being in each."""

    label = "fake room"

    def agency(self, seed: int):
        """A held-out fake room where the person moves things (and itself), and a being in
        it; the world's ``truth`` says who caused each change."""
        world = FakeWorld(seed=seed, person_moves=0.15, chatter=0.0)
        being = Being("agency-test", world)
        being.join()
        return world, being

    def twins(self, seed: int):
        """Two identical held-out fake rooms with nobody else in them, a being in each."""
        world = FakeWorld(seed=seed, person=False)
        twin = FakeWorld(seed=seed, person=False)        # an identical room
        being, other = Being("own-body", world), Being("other-body", twin)
        being.join()
        other.join()
        return world, being, twin, other


def agency_test(actor: Actor, episodes: int = 4, ticks: int = 60, seed: int = HELD_OUT_SEED,
                margin: float = 0.05, rooms=None) -> AgencyTest:
    """``rooms``: where (``FakeRooms`` by default; ``reference.ReferenceRooms`` for the
    reference world in a given body)."""
    rng = random.Random(seed)
    rooms = rooms or FakeRooms()
    every: List[Tick] = []
    for episode in range(episodes):
        world, being = rooms.agency(seed + episode)
        every.extend(trace(actor, world, being, ticks, babble, rng))
    scores = {}
    instant = {}
    for name, shuffle in (("real", None), ("shuffled", random.Random(seed + 1))):
        prediction = predict(actor.model, every, shuffle)
        felt = felt_by(actor.model, prediction, every)
        claimed = control_of(prediction["things"], prediction["things_null"])
        own, others, own_c, others_c = [], [], [], []
        for i, tick in enumerate(every):
            for n, ident in enumerate(tick.ids):
                if ident is None or not _changed(tick, n):
                    continue
                label = tick.labels.get(ident.split(":", 1)[-1] if ident.startswith("mirror:") else ident)
                if label == "self":
                    own.append(float(felt[i, n]))
                    own_c.append(float(claimed[i, n]))
                elif label == "other":
                    others.append(float(felt[i, n]))
                    others_c.append(float(claimed[i, n]))
        scores[name] = auroc(own, others)
        instant[name] = auroc(own_c, others_c)
        counts = (len(own), len(others))
    real, shuffled = scores["real"], scores["shuffled"]
    # real == real: not NaN (an AUROC with no changes of one kind or the other is NaN).
    ok = (real == real) and real > 0.5 + margin and real > shuffled + margin
    return AgencyTest(auroc=real, shuffled=shuffled, instantaneous=instant["real"],
                      self_changes=counts[0], other_changes=counts[1], passed=bool(ok))


# ------------------------------------------------------------- (b) contingency
@dataclass
class ContingencyTest:
    """(b) Contingency self-recognition's result: the mean agency it attributes to its own
    reflection in a live mirror and in a replaying one, with the same gap under shuffled
    efference copies and for the person's reflection as controls."""

    live: float
    replay: float
    shuffled_gap: float
    person_gap: float
    seen: Tuple[int, int]
    passed: bool
    trained: str = "the cerebellum predicts the next moment from its efference copy"
    held_out: str = "a mirror that replays it never occurs in its life"

    @property
    def gap(self) -> float:
        """Agency attributed to the live reflection minus that attributed to the replay."""
        return self.live - self.replay

    def describe(self) -> str:
        """The result in one line, as ``/embodied`` prints it."""
        return (f"(b) contingency self-recognition: agency it attributes to its reflection "
                f"{self.live:.3f} live vs {self.replay:.3f} for a look-alike that does not "
                f"move with it (gap {self.gap:+.3f}; shuffled efference {self.shuffled_gap:+.3f}; "
                f"the person's reflection {self.person_gap:+.3f}; seen {self.seen[0]}/{self.seen[1]} "
                f"ticks) -> {'PASS' if self.passed else 'fail'}")


def contingency_test(actor: Actor, episodes: int = 4, ticks: int = 40,
                     seed: int = HELD_OUT_SEED, margin: float = 0.02) -> ContingencyTest:
    """(b) Its reflection in a live mirror against the same mirror replaying it, its body
    moved by ``babble`` in held-out rooms. Passes when the live-minus-replay agency gap
    exceeds ``margin`` and exceeds the gap with shuffled efference copies by ``margin``."""
    rng = random.Random(seed)
    readings: Dict[Tuple[str, str, str], List[float]] = {}
    seen = {}
    for condition in ("live", "replay"):
        every: List[Tick] = []
        for episode in range(episodes):
            world, being = mirror_room(seed + episode, condition)
            every.extend(trace(actor, world, being, ticks, babble, rng))
        seen[condition] = sum(1 for t in every if f"mirror:{'self-test'}" in t.ids)
        for name, shuffle in (("real", None), ("shuffled", random.Random(seed + 2))):
            prediction = predict(actor.model, every, shuffle)
            felt = felt_by(actor.model, prediction, every)
            for who, ident in (("self", "mirror:self-test"), ("person", "mirror:Ada")):
                values = [float(felt[i, t.ids.index(ident)]) for i, t in enumerate(every)
                          if ident in t.ids and _changed(t, t.ids.index(ident))]
                readings[(condition, name, who)] = values

    def mean(key) -> float:
        values = readings.get(key, [])
        return sum(values) / len(values) if values else 0.0

    live, replay = mean(("live", "real", "self")), mean(("replay", "real", "self"))
    shuffled_gap = mean(("live", "shuffled", "self")) - mean(("replay", "shuffled", "self"))
    person_gap = mean(("live", "real", "person")) - mean(("replay", "real", "person"))
    ok = (live - replay) > margin and (live - replay) > shuffled_gap + margin
    return ContingencyTest(live=live, replay=replay, shuffled_gap=shuffled_gap,
                           person_gap=person_gap, seen=(seen["live"], seen["replay"]),
                           passed=bool(ok))


# ------------------------------------------------------------- (d) ownership
@dataclass
class OwnershipTest:
    """(d) Body ownership's result: the error of its efference-copy prediction of its own
    next body state and of another body's, with the other/own ratio under shuffled copies as
    the control."""

    own_error: float
    other_error: float
    shuffled_ratio: float
    passed: bool
    trained: str = "the cerebellum predicts its own body's next state from its efference copy"
    held_out: str = "another body's proprioception is never part of its life"

    @property
    def ratio(self) -> float:
        """Other body's error over its own: above 1 when its prediction is about its own
        body."""
        return self.other_error / max(self.own_error, 1e-9)

    def describe(self) -> str:
        """The result in one line, as ``/embodied`` prints it."""
        return (f"(d) body ownership: its efference copy predicts its own next body state "
                f"with error {self.own_error:.4f} and another body's with {self.other_error:.4f} "
                f"(ratio {self.ratio:.2f}; shuffled efference {self.shuffled_ratio:.2f}) -> "
                f"{'PASS' if self.passed else 'fail'}")


def ownership_test(actor: Actor, episodes: int = 3, ticks: int = 60, seed: int = HELD_OUT_SEED,
                   margin: float = 0.1, rooms=None) -> OwnershipTest:
    """``rooms`` as for ``agency_test``: the other body is in an identical room (and, in
    ``ReferenceRooms``, a body of the same build)."""
    rng = random.Random(seed)
    rooms = rooms or FakeRooms()
    mine: List[Tick] = []
    theirs: List[torch.Tensor] = []
    for episode in range(episodes):
        world, being, twin, other = rooms.twins(seed + episode)
        other_rng = random.Random(seed + 100 + episode)
        being.perceiver = Perceiver(actor.cfg.scene_objects)
        actor.reset()
        for _ in range(ticks):
            moments, outputs = actor.perceive([being])
            moment = moments[0]
            action, option = babble(being, moment, rng)
            copy = torch.tensor(efference(action, target_kind(option)))
            other_moment = other.perceiver.moment(other.observation)
            other_action, _ = babble(other, other_moment, other_rng)
            feel = sent_and_felt(actor.model, outputs, [moment], [action])
            after = being.send(action, target_kind(option))
            feel([being], [(moment, after)])
            other_after = other.send(other_action, "none")
            theirs.append(torch.tensor(body_change(other_moment, other_after)))
            mine.append(Tick(things=outputs["scene_tokens"][0].float().cpu(),
                             body=outputs["scene_body_token"][0].float().cpu(),
                             memory=outputs["memory"][0].float().cpu(), copy=copy,
                             change=torch.zeros(1), mask=torch.zeros(1),
                             body_change=torch.tensor(body_change(moment, after)),
                             ids=[], labels={}, build=_build(outputs)))

    def errors(shuffle) -> Tuple[float, float]:
        prediction = predict(actor.model, mine, shuffle)["body"].float().cpu()
        own = (prediction - torch.stack([t.body_change for t in mine])).pow(2).mean()
        other = (prediction - torch.stack(theirs)).pow(2).mean()
        return float(own), float(other)

    own, other = errors(None)
    s_own, s_other = errors(random.Random(seed + 3))
    shuffled_ratio = s_other / max(s_own, 1e-9)
    ratio = other / max(own, 1e-9)
    return OwnershipTest(own_error=own, other_error=other, shuffled_ratio=shuffled_ratio,
                         passed=bool(ratio > 1.0 + margin and ratio > shuffled_ratio + margin))


# ------------------------------------------------------------------ battery
@dataclass
class Battery:
    """The four measures, and the mark test's scorer on known policies (``plumbing``)."""

    mark: MarkTest
    contingency: ContingencyTest
    agency: AgencyTest
    ownership: OwnershipTest
    plumbing: Optional[Dict[str, MarkTest]] = None

    def results(self):
        """The four results in the order ``lines`` prints them."""
        return (self.mark, self.contingency, self.agency, self.ownership)


def run_battery(model, cfg, episodes: int = 10, with_plumbing: bool = True,
                age_years: float = 0.0, rooms: Optional[str] = None) -> Battery:
    """All four on ``model`` (a brain with a body), in held-out rooms. The mark test runs,
    for a brain that sees, in the fake room rendered, its mirror and the mark seen through the
    eyes alone (``EyesOnly``); for one without sight, in the reference world's own scenario
    when it is here (``rooms`` chooses another). The other three run in the fake room (they
    need a replaying mirror, a twin room, and who caused each change); the contingency test
    reads the agency the cerebellum gives the reflection's token, which only a token can carry."""
    from ..embodiment import reference

    sees = "vision" in getattr(cfg, "modalities", ())
    rooms = rooms or ("fake" if sees or not reference.available() else "reference")
    ticks = 120 if rooms == "reference" else 30
    was_training = model.training
    actor = Actor(model, cfg, age_years=age_years)
    try:
        battery = Battery(
            mark=mark_test(actor, episodes=episodes, ticks=ticks, rooms=rooms),
            contingency=contingency_test(actor, episodes=max(episodes // 3, 2)),
            agency=agency_test(actor, episodes=max(episodes // 3, 2)),
            ownership=ownership_test(actor, episodes=max(episodes // 4, 2)),
            plumbing=plumbing(episodes=episodes, ticks=ticks, rooms=rooms)
            if with_plumbing else None,
        )
    finally:
        model.train(was_training)
    return battery


def lines(battery: Battery) -> List[str]:
    """What ``/embodied`` prints: each measure, what was trained, what was held out."""
    out = ["Embodied self-awareness (held-out rooms; every test against its controls):"]
    for result in battery.results():
        out.append("  " + result.describe())
        out.append(f"      trained: {result.trained}")
        out.append(f"      held out: {result.held_out}")
    if battery.plumbing:
        checks = ", ".join(f"{name} {'passes' if r.passed else 'fails'}"
                           for name, r in battery.plumbing.items())
        out.append(f"  scorer check (mark test on known policies): {checks}")
    return out


def available(model) -> bool:
    """Whether ``model`` has a body to measure (a motor cortex: the scene modality)."""
    return getattr(model, "motor_cortex", None) is not None


def embodied_command(model, cfg, episodes: int = 10, age_years: float = 0.0) -> List[str]:
    """``/embodied``: the four measures on the live brain, or why there are none."""
    if not available(model):
        return ["This brain has no body: it was made without the scene modality "
                "(--modalities text,scene gives it one), so there is nothing embodied to "
                "measure. /aware measures the self it has."]
    return lines(run_battery(model, cfg, episodes=episodes, age_years=age_years))
