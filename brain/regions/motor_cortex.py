"""Motor cortex: a body's actions, chosen every moment from what the workspace holds.

Until this region existed the being had no motor output of any kind (``brain/brain.py``).
A brain made with the ``scene`` modality has a body in a world (``world/api.py``) and
this is what moves it. Each moment it reads the cognitive state (memory's readout and the
workspace's) and the workspace's tokens of the things it sees and of its own body, and
produces one ``Action``:

* **what to aim at** — attention over the things in view, plus "nothing" and "my own
  body": a pointer, so the target of a verb is one of the very tokens the workspace
  attended over, never an id it was told. Choosing its own body is how it touches itself
  (the mirror mark test, ``brain/eval/embodied.py``);
* **how to move** — forward, sideways, turning, and the gaze's change: continuous, a
  Gaussian around what it intends, read off the state *and the thing it aims at*, so
  "go to what I am looking at" is one step of computation rather than a search;
* **what to do** — one of ``world.api.VERBS``;
* **whether to speak** — and if so, the words are Broca's (``language_production``),
  never a template.

It learns by actor-critic with a critic of its own (the basal ganglia's value already
estimates something else — learning progress on cognitive actions), rewarded by the body:
needs reduced (eating when hungry, sleeping when tired, warmth when cold, pain avoided),
learning progress on what it engaged with, and being answered when it speaks
(``brain/embodiment/objective.py``). Early in life a scripted caregiver can guide it and
it imitates; that guidance fades as it grows.

**Instincts** (``brain/regions/instincts.py``): the brainstem's innate circuits push on the
locomotion's mean and the aim's logits from birth, added to what it chose, fading with age.

**The way back** (``brain/regions/compass.py``): the inner compass's push towards where a pressing need
was relieved (``compass_move``), added to the locomotion's mean as the instincts' is.

Every action is copied to the cerebellum (``brain/embodiment/forward.py``) — the
efference copy its sense of agency is made from.

**Which body.** Its state also reads the body descriptor (``outputs["scene_build"]``,
``brain/embodiment/bodies.py``): one motor cortex can act in bodies that walk, turn and
reach differently and learn what each needs. The reading starts at zero weight
(``docs/body-change.md``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from world.api import VERBS

from ..config import born_width
from ..embodiment.bodies import DESCRIPTOR
from ..embodiment.scene import BodyInput, build_of

LOCOMOTION = ("forward", "strafe", "turn", "look_yaw", "look_pitch")
#: Pointer options before the things in view.
NOTHING, SELF = 0, 1


@dataclass
class Choice:
    """One sampled (or given) action, as indices and raw values."""

    raw: torch.Tensor            # [B, 5] pre-squash locomotion (tanh(raw) is sent)
    verb: torch.Tensor           # [B] index into VERBS
    target: torch.Tensor         # [B] pointer option (0 nothing, 1 self, 2+n thing n)
    speak: torch.Tensor          # [B] 0/1


def pushes(outputs: Dict[str, torch.Tensor]) -> Optional[torch.Tensor]:
    """What pushes on the locomotion's raw mean this moment ``[B, 5]``: the brainstem's instincts
    (``instinct_move``) and the inner compass's way back (``compass_move``), summed; None when neither
    pushes."""
    found = [outputs.get(key) for key in ("instinct_move", "compass_move")]
    found = [push for push in found if push is not None]
    if not found:
        return None
    total = found[0]
    for push in found[1:]:
        total = total + push.to(total.device, total.dtype)
    return total


class MotorCortex(nn.Module):
    """A body's action each moment: a pointer over nothing, its own body and the things in view; a
    Gaussian over locomotion and gaze; a verb; whether to speak; and a critic's value of the
    state, for actor-critic learning."""

    def __init__(self, cfg):
        super().__init__()
        dim = cfg.model_dim
        self.scale_width = born_width(cfg)     # its pointer's scale, at the width it was born at
        self.state = nn.Sequential(nn.Linear(2 * dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
        # The "nothing" option's input: aiming at nothing in particular is a choice too.
        self.nothing = nn.Parameter(torch.randn(dim) * 0.02)
        self.locomotion = nn.Linear(dim, len(LOCOMOTION))
        self.log_std = nn.Parameter(torch.full((len(LOCOMOTION),), -0.5))
        self.verb = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, len(VERBS)))
        self.speak = nn.Linear(dim, 1)
        self.critic = nn.Sequential(nn.Linear(dim, dim // 2), nn.GELU(), nn.Linear(dim // 2, 1))
        nn.init.constant_(self.speak.bias, -2.0)      # a newborn is mostly quiet
        # Which body it acts in (zero at first, drawing nothing from the random stream).
        self.build = BodyInput(len(DESCRIPTOR), dim)

    @property
    def dtype(self) -> torch.dtype:
        """The precision the region's weights are held at."""
        return self.nothing.dtype

    # ------------------------------------------------------------------ reading
    def _inputs(self, outputs: Dict[str, torch.Tensor]):
        """What it acts from: the state ``(batch, dim)`` (memory's readout and the workspace, plus which
        body it is in), the pointer's options ``(batch, 2 + things, dim)`` (nothing, its body, each
        thing in view) and which of them are real ``(batch, 2 + things)``."""
        dtype = self.dtype
        memory = outputs.get("motor_input", outputs["memory_latent"]).to(dtype)    # connectome
        state = self.state(torch.cat([memory, outputs["workspace"].to(dtype)], dim=-1))
        things = outputs["scene_things"].to(dtype)                 # [B, N, D] workspace tokens
        batch = things.shape[0]
        state = state + self.build(build_of({"build": outputs.get("scene_build")}, batch,
                                            things.device, dtype))
        options = torch.cat([self.nothing.expand(batch, 1, -1).to(dtype),
                             outputs["scene_body"].to(dtype).unsqueeze(1), things], dim=1)
        valid = torch.cat([torch.ones(batch, 2, dtype=torch.bool, device=things.device),
                           outputs["scene_thing_mask"].bool()], dim=1)
        return state, options, valid

    def forward(self, outputs: Dict[str, torch.Tensor],
                target: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """The action distribution for this moment. ``target`` (pointer options ``[B]``)
        fixes what it aims at — the recorded choice when learning from it; otherwise the
        most likely target conditions the rest (``act`` samples one instead)."""
        state, options, valid = self._inputs(outputs)
        logits = self._pointer(state, options, valid, outputs)
        if target is None:
            target = logits.argmax(dim=-1)
        return self._heads(state, options, logits, target, pushes(outputs))

    def _pointer(self, state, options, valid, outputs) -> torch.Tensor:
        """The target's logits ``[B, 2 + things]`` in fp32: what its state attends to among the
        options, plus what the striatum says each is worth now (``striatal_values``, the basal
        ganglia's, ``Brain.encode``): the cortico-basal ganglia loop selects what the body goes for
        (Alexander, DeLong & Strick 1986), and the hypothalamus's pull on the striatum makes food
        worth more to a hungry body. Options it cannot aim at are masked."""
        scale = 1.0 / math.sqrt(self.scale_width)
        logits = (self.query(state).unsqueeze(1) * self.key(options)).sum(-1) * scale
        logits = logits.float()
        values = outputs.get("striatal_values")
        if values is not None and values.shape == logits.shape:
            logits = logits + values.to(logits.device, logits.dtype)
        aim = outputs.get("instinct_aim")
        if aim is not None and aim.shape == logits.shape:
            # The instincts' lean on what it aims at (``regions/instincts.py``): added, not imposed.
            logits = logits + aim.to(logits.device, logits.dtype)
        return logits.masked_fill(~valid, -1e4)

    def _heads(self, state, options, logits, target, move: Optional[torch.Tensor] = None
               ) -> Dict[str, torch.Tensor]:
        """The rest of the action distribution once ``target`` is fixed: the state plus the value of the
        option aimed at gives the intent, which the locomotion mean, verb logits and speak logit are
        read from; the critic reads the state alone. ``move`` (``[B, 5]``, the instincts' push,
        ``regions/instincts.py``) is added to the locomotion's mean: a bias the learned mean can outvote,
        in the distribution it samples from and learns by. Every output is in fp32."""
        rows = torch.arange(state.shape[0], device=state.device)
        aimed = self.value(options[rows, target.clamp(0, options.shape[1] - 1)])
        intent = state + aimed
        mean = self.locomotion(intent).float()
        if move is not None and move.shape == mean.shape:
            mean = mean + move.to(mean.device, mean.dtype)
        return {
            "target_logits": logits,
            "target": target,
            "mean": mean,
            "log_std": self.log_std.float().clamp(-3.0, 1.0).expand(state.shape[0], -1),
            "verb_logits": self.verb(intent).float(),
            "speak_logit": self.speak(intent).squeeze(-1).float(),
            "value": self.critic(state).squeeze(-1).float(),
        }

    # -------------------------------------------------------------------- acting
    @torch.no_grad()
    def act(self, outputs: Dict[str, torch.Tensor], greedy: bool = False,
            temperature: float = 1.0) -> Dict[str, object]:
        """Choose an action: sample (or take the most likely) target first, then the
        rest given it."""
        state, options, valid = self._inputs(outputs)
        logits = self._pointer(state, options, valid, outputs)
        t = max(float(temperature), 1e-3)
        target = (logits.argmax(-1) if greedy else
                  torch.distributions.Categorical(logits=logits / t).sample())
        out = self._heads(state, options, logits, target, pushes(outputs))
        std = out["log_std"].exp() * t
        raw = out["mean"] if greedy else out["mean"] + std * torch.randn_like(out["mean"])
        verb = (out["verb_logits"].argmax(-1) if greedy else
                torch.distributions.Categorical(logits=out["verb_logits"] / t).sample())
        speak_p = torch.sigmoid(out["speak_logit"])
        speak = (speak_p > 0.5).float() if greedy else torch.bernoulli(speak_p)
        choice = Choice(raw=raw, verb=verb, target=target, speak=speak)
        return {"choice": choice, "value": out["value"], "distribution": out,
                "log_prob": log_prob(out, choice)}


def log_prob(out: Dict[str, torch.Tensor], choice: Choice) -> torch.Tensor:
    """log pi(choice) under the distribution ``out`` (summed over its parts), ``[B]``."""
    return sum(log_prob_parts(out, choice).values())


def log_prob_parts(out: Dict[str, torch.Tensor], choice: Choice) -> Dict[str, torch.Tensor]:
    """log pi of each part of ``choice`` — moving, the verb, the target, speaking —
    each ``[B]``."""
    std = out["log_std"].exp()
    return {
        "move": torch.distributions.Normal(out["mean"], std).log_prob(choice.raw.float()).sum(-1),
        "verb": torch.distributions.Categorical(logits=out["verb_logits"]).log_prob(choice.verb),
        "target": torch.distributions.Categorical(logits=out["target_logits"]).log_prob(choice.target),
        "speak": -F.binary_cross_entropy_with_logits(out["speak_logit"], choice.speak.float(),
                                                     reduction="none"),
    }


def entropy(out: Dict[str, torch.Tensor]) -> torch.Tensor:
    """The distribution's entropy, ``[B]`` (continuous part up to a constant)."""
    gauss = out["log_std"].sum(-1)
    verb = torch.distributions.Categorical(logits=out["verb_logits"]).entropy()
    target = torch.distributions.Categorical(logits=out["target_logits"]).entropy()
    p = torch.sigmoid(out["speak_logit"])
    speak = -(p * p.clamp_min(1e-6).log() + (1 - p) * (1 - p).clamp_min(1e-6).log())
    return gauss + verb + target + speak


def squash(raw: torch.Tensor) -> torch.Tensor:
    """What is sent: each locomotion value in [-1, 1]."""
    return torch.tanh(raw)
