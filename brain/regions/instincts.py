"""Instincts: what a newborn does before it has learned anything, and what learning takes over from.

Wiring alone produces sensible behaviour: the fruit fly's whole-brain connectome, simulated with no
learning at all, turns a taste into feeding and a touch into grooming (Shiu et al., Nature 2024).
A human newborn has a few such circuits too, the primitive reflexes and the subcortical orienting
system, which act from birth and fade as the cortex matures (Johnson & Morton 1991 on the newborn's
subcortical orienting to faces; Zafeiriou 2004 on the primitive reflexes). Its body moved at random
before this and got hurt (``docs/local-test-report.md``, issue 20). Four circuits, in the parts that
hold them in a human brain (``docs/brain-anatomy.md``, "Instincts"):

* **withdrawal** (the spinal and brainstem withdrawal reflex): it draws back from a knock and does
  not walk on into where it was stopped; it moves more slowly in pain. It acts on the motor output
  (``brain/embodiment/reflex.py``), at the strength this region gives it (``strength``);
* **orienting** (the superior colliculus): eyes, then head and body, turn towards a voice, a face
  turned to it, a sudden sound, a thing that moves; and the motor cortex's aim leans to it;
* **startle** (the pontine reticular formation): a sudden loud sound or a thing coming at it fast
  makes it flinch back, and arousal rises: noradrenaline's level (the locus coeruleus,
  ``LocusCoeruleus.startled``) and the amygdala's salience (``Amygdala.startled``), as signals;
* **seeking** (the hypothalamus's need, through the colliculus's approach): hunger leans it towards
  a small, ripe-coloured thing it sees, cold towards a glowing one, the larger the warmer. The need is
  the hypothalamus's (``Hypothalamus.needs_of``: what the felt body lacks), the body's own without a
  felt state.

**What they read**: only what it perceives (``brain/embodiment/senses.py``'s ``world`` tensors):
each token's bearing, nearness, size, colour, state flags and motion, whether it is a voice, a sound
or a thing, a face turned to it (``faces``), and the body's needs. Never a word: the kind and name
of a thing are its words (``words``, ``names``), which nothing here reads, so nothing it says or
understands is given to it; and never a place: where the food and the fire are is what it sees.

**Biases, not overrides.** Each circuit's push is added to the motor cortex's distribution (the
locomotion's mean, the aim's logits: ``MotorCortex``), so what it samples, and what it learns from,
is the policy with the instinct in it, and a learned policy outvotes it by learning the opposite.

**They fade with age** (``brain/sensitive_periods.py``'s ``INSTINCTS``: each at full strength until
its ``peak`` age, then halving every ``half`` years down to its ``floor``; the curriculum's age), as
the primitive reflexes are integrated in the first year while a startle and a withdrawal remain.

**Learning tunes them.** Each has a gain (``gain``, the nights' kept value: a buffer, saved with the
brain) and the day's change on top (``trace``). By day (``tune``) each lived moment writes the trace
by a three-factor rule: how far the body went the instinct's way (eligibility) times how much better
than usual the moment turned out for the body (the reward less its running mean), at the rate of the
brainstem's plasticity at its age (``sensitive_periods``: the body's kind). One moment in
``HELD_EVERY`` is held out, never written. At night (``night``) the trace is judged on those held-out
moments: **kept** (folded into the gain) where they agree with the day's direction on at least
``LEAST`` moments, **let go** otherwise; either way a new day starts with none.

**Asleep, they rest**, as a sleeping baby's do: nothing it sees or hears turns it or draws it, hunger
and cold do not move it; only a sound as loud as wakes a sleeper startles it, and its pain wakes it as
its world says (a body in pain does not stay asleep), after which the withdrawal reflex acts again. A
thing coming at it is judged against its own walk towards it (the optic flow of its own movement),
so walking up to a table is not a looming thing.

**Configurable at birth** (``cfg.instincts``, ``--born-with instincts=...``): ``all`` (the default),
``off``, or the ones it is born with, ``orienting,startle``. A lesion switches one off for a while
(``silence``), as the lesion study does to a part.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from world.api import TICK_SECONDS

from ..embodiment.senses import FEATURES, LOCOMOTION, NEEDS, PROPRIOCEPTION, TYPES
from .neuromodulators import Float32Scales

#: The circuits, in their order in ``gain`` and ``trace``.
KINDS: Tuple[str, ...] = ("withdrawal", "orienting", "startle", "seeking")

# Each push is in the units of the motor cortex's raw locomotion (``tanh`` of it is sent): the
# policy's own spread there is about 0.6 at birth (``MotorCortex.log_std``).
ORIENT_TURN, ORIENT_LOOK, ORIENT_AIM = 1.0, 1.5, 2.0
FLINCH = 1.5
SEEK_TURN, SEEK_GO, SEEK_AIM = 1.0, 1.2, 3.0
#: Seeking walks up to what it seeks, not into it: food until a hand would reach it (metres: the
#: world's reach is about 1.1 from the body's centre), a fire until it is a metre off, where it warms;
#: the push forward fades over the last ``APPROACH`` metres before that.
REACH, WARM_ENOUGH, APPROACH = 1.0, 1.0, 0.6
#: A sound that begins startles from this loudness at its ears up (the feature, ``senses._spatial``: half
#: the loudness), fully ``LOUD_SPAN`` above it: a crash a metre away fully, its own fall's thud mostly, a
#: door or footsteps never; a voice only from ``SHOUT`` up, a shout close by, never one talking to it.
LOUD, SHOUT, LOUD_SPAN = 0.15, 0.5, 0.2
#: Asleep, only a sound as loud as wakes a sleeper startles it (the world's ``WAKE_LOUDNESS``, 0.5 at
#: its ears: this feature); nothing it sees does.
ROUSE = 0.25
#: The ``speed`` proprioception's scale back to metres a second (``senses.proprioception``: speed / 3).
SPEED_SCALE = 3.0
#: A thing comes at it fast: its nearness rose by this much in a tick (about 1.5 m/s at 1 m), fully at
#: ``LOOM + LOOM_SPAN``, when it is nearer than ``LOOM_NEAR`` (nearness, about 3 m).
LOOM, LOOM_SPAN, LOOM_NEAR = 0.05, 0.08, 0.25
#: The gain's range, and the day's change at most either way.
MAX_GAIN, LIMIT = 3.0, 0.5
#: The day's rule: its rate (times the plasticity at its age), the reward's running mean's momentum,
#: every this many moments held out for the night, and held-out moments a change needs to be judged.
ETA, MOMENTUM, HELD_EVERY, LEAST = 0.05, 0.98, 4, 8
#: Held-out moments kept for the night at most (the newest).
HELD_KEPT = 2048

_F = {name: index for index, name in enumerate(FEATURES)}
_M = {name: index for index, name in enumerate(LOCOMOTION)}


def parse(spec: Optional[str]) -> Tuple[str, ...]:
    """``cfg.instincts`` as the circuits a life is born with: ``all`` (or ``on``) every one, ``off``
    (or ``none``) none, or a comma list of ``KINDS``. A word it does not know is an error naming it."""
    text = str(spec if spec is not None else "all").strip().lower()
    if text in ("all", "on", ""):
        return KINDS
    if text in ("off", "none"):
        return ()
    chosen = [part.strip() for part in text.split(",") if part.strip()]
    unknown = [part for part in chosen if part not in KINDS]
    if unknown:
        raise ValueError(f"instincts: no {', '.join(map(repr, unknown))}; they are 'all', 'off' or any of "
                         f"{', '.join(KINDS)}")
    return tuple(kind for kind in KINDS if kind in chosen)


def _half_turn(sin: torch.Tensor, cos: torch.Tensor) -> torch.Tensor:
    """``sin(bearing / 2)``: 0 straight ahead, +1 behind on its left, -1 behind on its right; which way
    to turn, and how far, towards something at that bearing (left is positive, as ``turn`` is)."""
    return torch.sin(0.5 * torch.atan2(sin, cos))


class Instincts(Float32Scales, nn.Module):
    """The brainstem's innate circuits (the module docstring): from this moment's ``world`` tensors,
    each circuit's push on the motor cortex's locomotion and aim, and the startle; their gains,
    tuned by day and kept or let go at night. The gains stay float32 in a brain held in bf16
    (``Float32Scales``): a day's small steps would round away."""

    SCALES = ("gain", "trace")

    def __init__(self, cfg):
        super().__init__()
        from ..sensitive_periods import INSTINCTS

        self.years = float(getattr(cfg, "years", 30.0) or 30.0)
        #: The circuits it was born with (``cfg.instincts``).
        self.born: Tuple[str, ...] = parse(getattr(cfg, "instincts", "all"))
        #: How each fades with age (``sensitive_periods.INSTINCTS``).
        self.periods = dict(INSTINCTS)
        # What the nights kept of each circuit's gain, and the day's change on top: saved with the brain.
        self.register_buffer("gain", torch.ones(len(KINDS)))
        self.register_buffer("trace", torch.zeros(len(KINDS)))
        #: Circuits switched off for a while (a lesion, ``silence``): never saved.
        self.silenced: set = set()
        self._baseline: Optional[float] = None
        self._moments = 0
        #: The held-out moments of the day: (eligibility per circuit, the reward less its mean).
        self._held: List[Tuple[List[float], float]] = []
        #: What the day wrote: moments written, and the last night's decision.
        self.written = 0
        self.last_night: Dict[str, object] = {}

    # ------------------------------------------------------------------ strength
    def fade(self, kind: str, age: float) -> float:
        """How much of the newborn's strength circuit ``kind`` has at ``age`` years (1 at birth)."""
        period = self.periods.get(kind)
        return 1.0 if period is None else period.at(age)

    def strength(self, kind: str, age: float) -> float:
        """Circuit ``kind``'s strength now: its gain (the nights' and the day's) times its fade at ``age``
        years; 0 when it was not born with it or is silenced."""
        if kind not in self.born or kind in self.silenced:
            return 0.0
        index = KINDS.index(kind)
        gain = float((self.gain[index] + self.trace[index]).clamp(0.0, MAX_GAIN))
        return gain * self.fade(kind, age)

    def strengths(self, age: float) -> Dict[str, float]:
        """Every circuit's ``strength`` at ``age`` years."""
        return {kind: round(self.strength(kind, age), 6) for kind in KINDS}

    def age_of(self, age_fraction: Optional[torch.Tensor]) -> float:
        """Its age in years from the brain's ``age_fraction`` input (``Curriculum.age_fraction``)."""
        if age_fraction is None or not torch.is_tensor(age_fraction) or age_fraction.numel() == 0:
            return 0.0
        return float(age_fraction.reshape(-1)[0]) * self.years

    @contextmanager
    def silence(self, *kinds: str):
        """Switch ``kinds`` off inside the block (a lesion), each back as it was after it."""
        unknown = [k for k in kinds if k not in KINDS]
        if unknown:
            raise ValueError(f"no instinct {unknown}; they are {', '.join(KINDS)}")
        before = set(self.silenced)
        self.silenced |= set(kinds)
        try:
            yield self
        finally:
            self.silenced = before

    # ------------------------------------------------------------------ the circuits
    def forward(self, world: Optional[Dict[str, torch.Tensor]], age_fraction: Optional[torch.Tensor],
                needs: Optional[torch.Tensor] = None) -> Optional[Dict[str, torch.Tensor]]:
        """This moment's pushes from ``world`` (``senses.stack``'s tensors) at the age ``age_fraction``
        gives, its seeking driven by ``needs`` (``[B, 5]``, the hypothalamus's unmet needs,
        ``Hypothalamus.needs_of``: hunger first, cold third; None: the body's own, ``world["needs"]``):
        ``instinct_move`` ``[B, 5]`` added to the locomotion's raw mean, ``instinct_aim`` ``[B, 2 +
        N]`` added to the aim's logits (nothing and itself none), ``instinct_parts`` ``[B, K, 5]`` each
        circuit's push on locomotion, and ``startle`` ``[B]`` in [0, 1] (its strength in it). None
        without a world or with no circuit to act. Withdrawal acts on the motor output itself
        (``reflex.py``): its part here is zero."""
        if not isinstance(world, dict) or "features" not in world or not self.born:
            return None
        age = self.age_of(age_fraction)
        power = {kind: self.strength(kind, age) for kind in KINDS}
        features = world["features"].float()
        batch, count = features.shape[0], features.shape[1]
        device = features.device
        mask = world.get("mask")
        mask = (torch.ones(batch, count, dtype=torch.bool, device=device) if mask is None
                else mask.to(device).bool())
        types = world.get("types")
        types = (torch.zeros(batch, count, dtype=torch.long, device=device) if types is None
                 else types.to(device).long())
        real = mask.float()
        thing = (types == TYPES.index("thing")).float() * real
        voice = (types == TYPES.index("voice")).float() * real
        sound = (types == TYPES.index("sound")).float() * real
        sin, cos = features[..., _F["sin_bearing"]], features[..., _F["cos_bearing"]]
        turn_of = _half_turn(sin, cos)
        mine = features[..., _F["held_by_me"]]
        seen = thing * (1.0 - features[..., _F["reflection"]]) * (1.0 - mine)
        parts = torch.zeros(batch, len(KINDS), len(LOCOMOTION), device=device)
        aim = torch.zeros(batch, count, device=device)
        # Asleep, they rest: nothing it sees or hears turns it or draws it, and only a sound loud enough
        # to wake it startles it (``ROUSE``). The withdrawal reflex leaves a body that is not standing
        # alone (``reflex.py``); its pain wakes it, as its world says.
        body = world.get("body")
        asleep = (torch.zeros(batch, device=device) if body is None
                  else body.to(device).float()[:, PROPRIOCEPTION.index("asleep")].clamp(0.0, 1.0))
        awake = (1.0 - asleep).unsqueeze(-1)
        speed = (torch.zeros(batch, device=device) if body is None
                 else body.to(device).float()[:, PROPRIOCEPTION.index("speed")] * SPEED_SCALE)

        # Orienting (superior colliculus): a voice, a sudden sound, a face turned to it, a thing that moves.
        loud = features[..., _F["loudness"]]
        new = features[..., _F["new"]]
        faces = world.get("faces")
        faces = torch.zeros_like(loud) if faces is None else faces.to(device).float()
        moving = torch.clamp(features[..., _F["moving"]] + features[..., _F["waving"]]
                             + features[..., _F["pointing"]], 0.0, 1.0)
        salience = awake * (voice * torch.clamp(2.0 * loud, 0.0, 1.0)
                            + sound * new * torch.clamp(4.0 * loud, 0.0, 1.0)
                            + seen * torch.clamp(faces + 0.5 * moving, 0.0, 1.0))
        if power["orienting"] > 0.0:
            push = torch.tanh(2.0 * (salience * turn_of).sum(-1))
            parts[:, 1, _M["turn"]] = power["orienting"] * ORIENT_TURN * push
            parts[:, 1, _M["look_yaw"]] = power["orienting"] * ORIENT_LOOK * push
            aim = aim + power["orienting"] * ORIENT_AIM * salience * thing

        # Startle (pontine reticular formation): a sudden loud sound, or a thing coming at it fast.
        heard = (asleep.unsqueeze(-1) * ROUSE + (1.0 - asleep.unsqueeze(-1)) * LOUD)
        onset = new * (sound * torch.clamp((loud - heard) / LOUD_SPAN, 0.0, 1.0)
                       + voice * torch.clamp((loud - torch.maximum(heard, torch.full_like(heard, SHOUT)))
                                             / LOUD_SPAN, 0.0, 1.0))
        # A thing comes at it: its nearness rose more than its own walk towards it would raise it (the
        # optic flow of its own movement, discounted as the colliculus discounts it with the motor
        # command's copy: ``speed`` along the bearing, a tick's worth).
        nearness = features[..., _F["nearness"]]
        own = nearness * nearness * speed.unsqueeze(-1) * TICK_SECONDS * cos.clamp(min=0.0)
        looming = awake * seen * (nearness > LOOM_NEAR).float() * torch.clamp(
            (features[..., _F["d_nearness"]] - own - LOOM) / LOOM_SPAN, 0.0, 1.0)
        sudden = torch.clamp(torch.maximum(onset, looming).amax(-1), 0.0, 1.0)
        startle = sudden * min(power["startle"], 1.0)
        parts[:, 2, _M["forward"]] = -FLINCH * power["startle"] * sudden

        # Seeking (the hypothalamus's need, the colliculus's approach): hungry, towards a small ripe-
        # coloured thing; cold, towards a glowing one, the larger the warmer.
        if needs is not None:                                  # as the hypothalamus feels them
            from .hypothalamus import NEEDS as FELT

            needs = needs.to(device).float()
            hunger, cold = needs[:, FELT.index("energy")], needs[:, FELT.index("warmth")]
        elif world.get("needs") is not None:                   # as the body has them
            needs = world["needs"].to(device).float()
            hunger, cold = needs[:, NEEDS.index("hunger")], needs[:, NEEDS.index("cold")]
        if needs is not None and power["seeking"] > 0.0:
            size = features[..., _F["size"]]
            red, green, blue = (features[..., _F[c]] for c in ("red", "green", "blue"))
            colour = torch.stack([red, green, blue], dim=-1)
            saturated = torch.clamp(2.0 * (colour.amax(-1) - colour.amin(-1)), 0.0, 1.0)
            small = torch.clamp((0.15 - size) / 0.1, 0.0, 1.0)
            ripe = torch.clamp(0.5 + red - blue, 0.0, 1.0)
            food = seen * small * saturated * ripe
            glowing = seen * features[..., _F["lit"]] * torch.clamp(0.2 + 2.4 * size, 0.0, 1.0)
            pull = awake * (hunger.unsqueeze(-1) * food + cold.unsqueeze(-1) * glowing)
            parts[:, 3, _M["turn"]] = power["seeking"] * SEEK_TURN * torch.tanh(2.0 * (pull * turn_of).sum(-1))
            # Walking up to it, not into it: the push forward ends where a hand reaches food (``REACH``),
            # and where a fire is warm but does not burn (``WARM_ENOUGH``): beyond that the body only
            # bumps into the table, or burns.
            distance = features[..., _F["distance"]] * 10.0
            stop = (hunger.unsqueeze(-1) * food * REACH + cold.unsqueeze(-1) * glowing * WARM_ENOUGH) / (
                (hunger.unsqueeze(-1) * food + cold.unsqueeze(-1) * glowing).clamp(min=1e-6))
            far = torch.clamp((distance - stop) / APPROACH, 0.0, 1.0)
            parts[:, 3, _M["forward"]] = power["seeking"] * SEEK_GO * (pull * far * cos.clamp(min=0.0)).amax(-1)
            aim = aim + power["seeking"] * SEEK_AIM * pull
        prefix = torch.zeros(batch, 2, device=device)
        return {"instinct_move": parts.sum(1), "instinct_aim": torch.cat([prefix, aim], dim=1),
                "instinct_parts": parts, "startle": startle}

    # ------------------------------------------------------------------ the day and the night
    def tune(self, parts: torch.Tensor, sent: torch.Tensor, rewards: Sequence[float], age: float,
             withdrew: Optional[Sequence[bool]] = None, plasticity: float = 1.0) -> int:
        """One lived moment, by day: ``parts`` ``[B, K, 5]`` (``instinct_parts``), the raw locomotion
        sent ``[B, 5]`` (``life.raw_of``), each being's reward, ``withdrew`` whether the reflex acted on
        each (``reflex.py``), and ``plasticity`` (the brainstem's at ``age`` years). Each circuit's
        eligibility is how far the body went its way (its push's direction against what was sent, in
        [-1, 1]; the reflex's 1 where it acted); the trace moves by ``ETA x plasticity x (reward - its
        mean) x eligibility``, bounded by ``LIMIT``. A held-out moment is kept for the night instead.
        Returns the rows written. ``age`` is the age the moment was lived at: a circuit with no strength
        left at it (one it was not born with, or faded to a floor of nothing) is not tuned."""
        parts = parts.detach().float().cpu()
        sent = sent.detach().float().cpu()
        written = 0
        for row, reward in enumerate(rewards):
            reward = float(reward)
            if not math.isfinite(reward):
                continue
            baseline = reward if self._baseline is None else self._baseline
            advantage = reward - baseline
            self._baseline = MOMENTUM * baseline + (1.0 - MOMENTUM) * reward
            eligibility = []
            for index, kind in enumerate(KINDS):
                if kind == "withdrawal":
                    acted = bool(withdrew[row]) if withdrew is not None and row < len(withdrew) else False
                    eligibility.append(1.0 if acted else 0.0)
                    continue
                push = parts[row, index]
                size = float(push.norm())
                eligibility.append(0.0 if size < 1e-6 else max(min(float(push @ sent[row]) / size, 1.0), -1.0))
            self._moments += 1
            if self._moments % HELD_EVERY == 0:
                self._held.append((eligibility, advantage))
                del self._held[:-HELD_KEPT]
                continue
            step = torch.tensor([ETA * plasticity * advantage * e if self.fade(k, age) > 0.0 and k in self.born
                                 else 0.0 for k, e in zip(KINDS, eligibility)])
            if torch.isfinite(step).all():
                self.trace.copy_((self.trace + step.to(self.trace.device)).clamp(-LIMIT, LIMIT))
                written += 1
        self.written += written
        return written

    @torch.no_grad()
    def night(self) -> Dict[str, object]:
        """The day's change judged on its held-out moments: each circuit's trace is **kept** (folded into
        ``gain``) where at least ``LEAST`` held-out moments it acted in agree with its direction (their
        mean of reward-less-mean times eligibility has its sign), **let go** otherwise. A new day then
        starts with no trace and no held-out moments. Returns the decision with its numbers."""
        decision: Dict[str, Dict[str, object]] = {}
        for index, kind in enumerate(KINDS):
            change = float(self.trace[index])
            acted = [(e[index], a) for e, a in self._held if abs(e[index]) > 1e-6]
            evidence = sum(e * a for e, a in acted) / len(acted) if acted else 0.0
            kept = abs(change) > 1e-9 and len(acted) >= LEAST and evidence * change > 0.0
            if kept:
                self.gain[index] = float((self.gain[index] + change).clamp(0.0, MAX_GAIN))
            decision[kind] = {"change": round(change, 6), "held_out": len(acted),
                              "evidence": round(evidence, 6), "kept": kept,
                              "gain": round(float(self.gain[index]), 6)}
        self.trace.zero_()
        self._held, self._moments, self.written = [], 0, 0
        kept = [k for k, d in decision.items() if d["kept"]]
        moved = [k for k, d in decision.items() if abs(float(d["change"])) > 1e-9]
        summary = ("instincts: nothing changed by day" if not moved else
                   "instincts: " + ", ".join(f"{k} {'kept' if decision[k]['kept'] else 'let go'} "
                                             f"({float(decision[k]['change']):+.3f}, gain "
                                             f"{float(decision[k]['gain']):.3f})" for k in moved))
        self.last_night = {"summary": summary, "kept": bool(kept), "report": decision}
        return dict(self.last_night)


def instincts_of(model) -> Optional[Instincts]:
    """The instincts of ``model`` (a ``Brain``: its brainstem holds them), or None."""
    return getattr(getattr(model, "brainstem", None), "instincts", None)

