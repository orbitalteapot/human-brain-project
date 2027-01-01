"""Learning a new body: body babbling and self-observation, measured as it goes.

After a change of body (``change_body.py``) the being has the self, the memories and
the skills it had, and a forward model of a body it no longer has: its efference copy
predicts what the old body's commands did, so what it does now surprises it, and the
measures that read that model — its sense of agency and of owning its body
(``brain/eval/embodied.py``) — fall. An infant, and an adult with a new limb or a
prosthesis, learns a body the same way: by moving it and watching what happens.

**The schedule.** ``Adaptation`` lives short episodes in the reference world, in the new
body (``reference.ReferenceRooms`` and ``bodied.BodiedWorld``), cycling through three
rooms, several beings side by side (one per room):

* ``company`` — **body babbling** in the kitchen while someone else (Ada) walks about
  and moves things: turning, looking, stepping, waving at random, so what its commands
  do is seen against what happens without them;
* ``mirror`` — **the mirror**: babbling 1.5 m from the hall mirror, its reflection
  moving with it (and an opaque id, as the world hides reflections);
* ``hands`` — **its own hands**: at the kitchen table, picking things up, carrying them
  while it moves, putting them down, touching itself.

Every few ticks it learns from what it just lived: the cerebellum's forward model is
trained to predict, from the efference copy and the body descriptor, how each thing and
its own body changed (``forward.efference_loss`` — efference copy against outcome).
**Only the body's own parameters learn** (``FORWARD_MODEL``): the forward model, and the
body's token (proprioception, the body descriptor's reading). Everything else — the
self, memory, language, perception, choosing — is held exactly as it was, so learning
the body cannot cost it who it is; ``brain/eval/body_change.py`` checks that. The motor
cortex re-learns what its commands achieve afterwards, in life (its actor-critic, with
exploration re-opened by ``change_body``).

**Measured.** ``measure`` runs (c) agency and (d) body ownership in the reference world
in a given body, each against its chance level (AUROC 0.5; error ratio 1.0) and its
shuffled-efference control; ``curve`` gives them before a change, right after it, and
after each stretch of adaptation.
"""

from __future__ import annotations

import contextlib
import random
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch

from world.api import Action

from . import bodies
from .forward import efference_loss
from .life import Actor, Being, sent_and_felt, target_kind
from .wiring import believed
from .senses import CHANGE, Perceiver, body_change, change, efference, stack

#: The body's own parameters: what a change of body adapts (``change_body.py``).
BODY_SPECIFIC = ("motor_cortex.", "cerebellum.efference.", "scene_cortex.proprioception.",
                 "scene_cortex.efference.", "scene_cortex.own_embedding",
                 "scene_cortex.build.")
#: What the adaptation phase trains: the forward model and the body's own token.
FORWARD_MODEL = ("cerebellum.efference.", "scene_cortex.proprioception.",
                 "scene_cortex.own_embedding", "scene_cortex.build.")
#: The rooms of the schedule, in order.
PHASES = ("company", "mirror", "hands")


def body_specific(name: str) -> bool:
    """Whether the parameter ``name`` belongs to the body (``BODY_SPECIFIC``)."""
    return name.startswith(BODY_SPECIFIC)


@contextlib.contextmanager
def only_training(model: torch.nn.Module, prefixes: Sequence[str]):
    """Within: only parameters named with ``prefixes`` take gradient; restored after."""
    saved = {name: p.requires_grad for name, p in model.named_parameters()}
    try:
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name.startswith(tuple(prefixes)) and saved[name])
        yield [p for name, p in model.named_parameters()
               if name.startswith(tuple(prefixes)) and saved[name]]
    finally:
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(saved[name])


# ------------------------------------------------------------------ policies
def babble(being: Being, moment, rng: random.Random) -> Tuple[Action, int]:
    """Motor babbling, as the embodied measures move a body (``eval.embodied.babble``)."""
    from ..eval.embodied import babble as measured

    return measured(being, moment, rng)


def handle(being: Being, moment, rng: random.Random) -> Tuple[Action, int]:
    """Its own hands: pick up what is near, carry it about, put it down, touch itself."""
    observation = being.observation
    holding = observation.body.holding
    roll = rng.random()
    if holding:
        if roll < 0.06:
            return Action(verb="put"), 0
        if roll < 0.09:
            return Action(verb="drop"), 0
        return babble(being, moment, rng)
    if roll < 0.04:
        return Action(verb="touch", target=observation.agent), 1
    if roll < 0.25:
        near = [s for s in observation.seen if s.kind not in _FIXED and s.distance < 1.8]
        if near:
            target = min(near, key=lambda s: s.distance).id
            return Action(verb="grab", target=target), moment.option_of(target)
    return babble(being, moment, rng)


#: Kinds that are part of the house, never picked up.
_FIXED = {"person", "table", "counter", "sink", "stove", "fire", "bed", "bedside table",
          "sofa", "television", "desk", "shelf", "tree", "bench", "door", "window", "mirror",
          "wall"}
POLICY = {"company": babble, "mirror": babble, "hands": handle}


# ---------------------------------------------------------------- the schedule
@dataclass
class Lived:
    """One tick of one being, as the forward model learns from it."""

    world: Dict[str, torch.Tensor]       # this moment's ``stack`` row
    memory: torch.Tensor                 # [M] (from the whole brain, held fixed)
    copy: torch.Tensor                   # [E] the efference copy of what it sent
    change: torch.Tensor                 # [N, C]
    mask: torch.Tensor                   # [N]
    body_change: torch.Tensor            # [P]
    ok: float = 1.0                      # 0: a robot's safety layer refused or clipped it


@dataclass
class Adaptation:
    """Learning ``body`` by babbling and self-observation (see the module docstring).

    ``body`` may be several bodies: the rooms then take turns among them (practice in
    each — what lets one brain keep more than one body, ``docs/body-change.md``)."""

    model: torch.nn.Module
    cfg: object
    body: object = None
    beings: int = 3
    episode: int = 40
    window: int = 8
    lr: float = 3e-3
    seed: int = 0
    train: Sequence[str] = FORWARD_MODEL
    rooms: Optional[object] = None
    steps: int = 0
    history: List[Dict[str, float]] = field(default_factory=list)

    def __post_init__(self):
        from .reference import ReferenceRooms

        several = isinstance(self.body, (list, tuple))
        self.bodies = [bodies.load(b) for b in (self.body if several else [self.body])]
        self.body = self.bodies[0]
        if self.rooms is None:
            self.rooms = [ReferenceRooms(b) for b in self.bodies]
        elif not isinstance(self.rooms, (list, tuple)):
            self.rooms = [self.rooms]
        self.actor = Actor(self.model, self.cfg)
        self.rng = random.Random(self.seed)
        self._room = 0
        self._ages: List[int] = []
        self._phases: List[str] = []
        self._beings: List[Being] = []
        self.params = [p for name, p in self.model.named_parameters()
                       if name.startswith(tuple(self.train)) and p.requires_grad]
        self.optimizer = torch.optim.Adam(self.params, lr=self.lr)

    # --------------------------------------------------------------- rooms
    def _new_room(self, slot: int) -> None:
        phase = PHASES[(slot + self._room) % len(PHASES)]
        rooms = self.rooms[(self._room // len(PHASES)) % len(self.rooms)]
        self._room += 1
        _, being = getattr(rooms, phase)(self.seed * 1000 + self._room)
        being.perceiver = Perceiver(self.cfg.scene_objects)
        if slot < len(self._beings):
            self._beings[slot], self._phases[slot], self._ages[slot] = being, phase, 0
        else:
            self._beings.append(being)
            self._phases.append(phase)
            self._ages.append(0)

    def _rooms(self) -> None:
        while len(self._beings) < self.beings:
            self._new_room(len(self._beings))
        renewed = False
        for slot, age in enumerate(self._ages):
            if age >= self.episode:
                self._new_room(slot)
                renewed = True
        if renewed:
            self.actor.reset()                 # a new room: memory starts again

    # ---------------------------------------------------------------- living
    @torch.no_grad()
    def live(self, ticks: int) -> List[Lived]:
        """``ticks`` ticks for every being, babbling as its room says; what it lived."""
        out: List[Lived] = []
        cfg = self.cfg
        for _ in range(ticks):
            self._rooms()
            beings = self._beings
            moments, outputs = self.actor.perceive(beings)
            plans = [POLICY[phase](being, moment, self.rng)
                     for being, moment, phase in zip(beings, moments, self._phases)]
            actions = [a for a, _ in plans]
            options = [moment.option_of(a.target) if a.target else o
                       for (a, o), moment in zip(plans, moments)]
            feel = sent_and_felt(self.model, outputs, moments, actions)
            # As the brain had it: where it is and which way it faces by its inner compass.
            world = believed(self.model, stack(moments, self.actor.tokenizer, cfg), outputs)
            afters = [being.send(action, target_kind(option))
                      for being, action, option in zip(beings, actions, options)]
            feel(beings, list(zip(moments, afters)))
            count = int(cfg.scene_objects)
            for row, (moment, action, option, after) in enumerate(
                    zip(moments, actions, options, afters)):
                rows, mask = change(moment, after)
                padded, padded_mask = torch.zeros(count, len(CHANGE)), torch.zeros(count)
                for n, (values, m) in enumerate(zip(rows[:count], mask[:count])):
                    padded[n], padded_mask[n] = torch.tensor(values), m
                out.append(Lived(world={k: v[row] for k, v in world.items()},
                                 memory=outputs["memory"][row].detach().float().cpu(),
                                 copy=torch.tensor(efference(action, target_kind(option))),
                                 change=padded, mask=padded_mask,
                                 body_change=torch.tensor(body_change(moment, after)),
                                 ok=0.0 if getattr(after, "limited", False) else 1.0))
            self._ages = [age + 1 for age in self._ages]
        return out

    def loss(self, lived: Sequence[Lived]) -> torch.Tensor:
        """Efference copy against outcome, over ``lived`` (with gradient into the body's
        own parameters only, inside ``only_training``)."""
        model = self.model
        device = next(model.parameters()).device
        dtype = self.cfg.torch_dtype
        world = {k: torch.stack([t.world[k] for t in lived]).to(device) for k in lived[0].world}
        embedding = model.language_cortex.embedding
        pad = int(embedding.padding_idx) if embedding.padding_idx is not None else 0
        scene = model.scene_cortex(world, embedding, pad=pad)
        predicted = model.cerebellum.efference(
            scene["tokens"], scene["body"], torch.stack([t.memory for t in lived]).to(device, dtype),
            torch.stack([t.copy for t in lived]).to(device, dtype), build=scene["build"])
        return efference_loss(predicted, torch.stack([t.change for t in lived]).to(device),
                              torch.stack([t.mask for t in lived]).to(device),
                              torch.stack([t.body_change for t in lived]).to(device),
                              torch.tensor([t.ok for t in lived], device=device))

    def step(self) -> Dict[str, float]:
        """Live ``window`` ticks and learn from them once."""
        was_training = self.model.training
        lived = self.live(self.window)
        self.model.eval()                      # no dropout: the body's token as perceived
        with only_training(self.model, self.train):
            self.optimizer.zero_grad(set_to_none=True)
            loss = self.loss(lived)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.params, 1.0)
            self.optimizer.step()
        self.model.train(was_training)
        self.steps += 1
        row = {"step": float(self.steps), "efference": float(loss.detach())}
        self.history.append(row)
        return row

    def run(self, steps: int, every: int = 0,
            each: Optional[Callable[[int], None]] = None) -> List[Dict[str, float]]:
        """Take ``steps`` steps, calling ``each(steps_so_far)`` every ``every`` steps when given.
        Returns every step's row so far (``history``)."""
        for _ in range(steps):
            self.step()
            if every and each is not None and self.steps % every == 0:
                each(self.steps)
        return self.history


# ------------------------------------------------------------------ measuring
CHANCE = {"agency_auroc": 0.5, "ownership_ratio": 1.0}


def measure(model, cfg, body=None, episodes: int = 4, ticks: int = 60,
            seed: Optional[int] = None, rooms=None) -> Dict[str, float]:
    """(c) agency and (d) body ownership in the reference world in ``body``, with their
    shuffled-efference controls; chance levels in ``CHANCE``."""
    from ..eval.embodied import HELD_OUT_SEED, agency_test, ownership_test
    from .reference import ReferenceRooms

    rooms = rooms or ReferenceRooms(body)
    seed = HELD_OUT_SEED if seed is None else seed
    actor = Actor(model, cfg)
    was_training = model.training
    try:
        agency = agency_test(actor, episodes=episodes, ticks=ticks, seed=seed, rooms=rooms)
        ownership = ownership_test(actor, episodes=max(episodes - 1, 1), ticks=ticks, seed=seed,
                                   rooms=rooms)
    finally:
        model.train(was_training)
    return {"agency_auroc": agency.auroc, "agency_shuffled": agency.shuffled,
            "agency_passed": float(agency.passed),
            "self_changes": float(agency.self_changes), "other_changes": float(agency.other_changes),
            "ownership_ratio": ownership.ratio, "ownership_shuffled": ownership.shuffled_ratio,
            "own_error": ownership.own_error, "other_error": ownership.other_error,
            "ownership_passed": float(ownership.passed)}


def describe(label: str, row: Dict[str, float]) -> str:
    """One line of a measure's row: agency and ownership, each beside its shuffled control and
    chance."""
    return (f"{label:>22s}  agency AUROC {row['agency_auroc']:.3f} (shuffled "
            f"{row['agency_shuffled']:.3f}, chance 0.5)  ownership ratio "
            f"{row['ownership_ratio']:.2f} (shuffled {row['ownership_shuffled']:.2f}, chance 1.0)"
            f"  own-body error {row['own_error']:.4f}")


def curve(model, cfg, new_body, steps: int = 200, points: Iterable[int] = (),
          episodes: int = 4, ticks: int = 60, seed: int = 0,
          log: Callable[[str], None] = print) -> List[Dict[str, float]]:
    """Agency and ownership in ``new_body`` now, then after each of ``points`` steps of
    adaptation (and after ``steps``). Rows: ``{"step": n, ...measure}``."""
    marks = sorted({int(p) for p in points if 0 < int(p) < steps} | {steps})
    rows = [{"step": 0.0, **measure(model, cfg, new_body, episodes, ticks)}]
    log(describe(f"{bodies.load(new_body).name} step 0", rows[-1]))
    adaptation = Adaptation(model, cfg, new_body, seed=seed)
    done = 0
    for mark in marks:
        adaptation.run(mark - done)
        done = mark
        rows.append({"step": float(mark), **measure(model, cfg, new_body, episodes, ticks),
                     "efference": adaptation.history[-1]["efference"]})
        log(describe(f"{bodies.load(new_body).name} step {mark}", rows[-1]))
    return rows
