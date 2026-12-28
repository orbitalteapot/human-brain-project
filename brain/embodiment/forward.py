"""The cerebellum's body model: what its own action will change, from the efference copy.

Every action the motor cortex sends is copied here. From the state it is in, the things
it sees and that copy, the cerebellum predicts the next moment — how each thing in view
will have moved and changed, and how its own body will have — **twice**: once with the
action it sent, once with no action at all. Both predictions are trained against what
actually happened (``agency_loss``'s rule, ``brain/selfhood/agency.py``): where the
action does not matter they converge, and only where it does can the one that knows it
be better.

That difference is its **sense of agency**, per thing:

* ``control``  — before anything happens: how much of the change it predicts for a
  thing is the action's doing (the two predictions apart, over their size);
* ``realized`` — once the next moment arrives: how much knowing the action improved the
  prediction of that thing. Turning its head moves everything it sees, and that is its
  doing; a cup the person carries away moves the same way whatever it does, and that
  is not. Measured by ``brain/eval/embodied.py`` against who really caused each change.

The same pair, for its own body against another's, is body ownership: its efference
copy predicts its own next posture and motion, and nobody else's.

The copy and the no-action row start at zero, so at birth both predictions are the same
and it claims no agency at all; anything it claims later was learned by being right.

**Which body.** The same command moves a human body and a robot's differently: forward
at 1.0 is 1.4 m/s in one, 0.6 m/s in the other. The forward model reads the body
descriptor (``brain/embodiment/bodies.py``) twice: into its context (what this body is
like), and as a **gain on the efference copy**, per component (how much of each
command this body does). Both start at zero — a gain of exactly one — so a brain made
before them predicts exactly as it did; what they come to hold is learned by being right
in more than one body (``docs/body-change.md``).
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .bodies import DESCRIPTOR
from .scene import BodyInput, build_of
from .senses import CHANGE, EFFERENCE, PROPRIOCEPTION


class EfferenceModel(nn.Module):
    """The forward model: from the scene's tokens, the memory and the efference copy, the next
    change of each thing and of its own body, predicted twice (with the action and with none). See
    the module docstring."""

    def __init__(self, cfg, hidden: Optional[int] = None):
        super().__init__()
        dim, memory = cfg.model_dim, cfg.memory_dim
        hidden = hidden or max(dim, 64)
        self.copy = nn.Linear(len(EFFERENCE), memory)
        nn.init.zeros_(self.copy.weight)
        nn.init.zeros_(self.copy.bias)
        self.null = nn.Parameter(torch.zeros(memory))
        self.context = nn.Linear(memory, hidden)
        width = dim + hidden + memory
        self.thing = nn.Sequential(nn.Linear(width, hidden), nn.GELU(),
                                   nn.Linear(hidden, len(CHANGE)))
        self.body = nn.Sequential(nn.Linear(width, hidden), nn.GELU(),
                                  nn.Linear(hidden, len(PROPRIOCEPTION)))
        # Which body (zero at first: a gain of one, no context; no random draws).
        self.build = BodyInput(len(DESCRIPTOR), hidden)
        self.gain = BodyInput(len(DESCRIPTOR), len(EFFERENCE))

    @property
    def dtype(self) -> torch.dtype:
        """The dtype its parameters are kept in."""
        return self.null.dtype

    def _predict(self, things, body, context, intent):
        count = things.shape[1]
        per_thing = torch.cat([things, context.unsqueeze(1).expand(-1, count, -1),
                               intent.unsqueeze(1).expand(-1, count, -1)], dim=-1)
        return self.thing(per_thing), self.body(torch.cat([body, context, intent], dim=-1))

    def forward(self, things: torch.Tensor, body: torch.Tensor, memory: torch.Tensor,
                action: torch.Tensor, build: Optional[torch.Tensor] = None
                ) -> Dict[str, torch.Tensor]:
        """``things`` [B, N, D] and ``body`` [B, D] (the scene cortex's tokens),
        ``memory`` [B, M], ``action`` [B, len(EFFERENCE)] the efference copy, ``build``
        [B, len(DESCRIPTOR)] which body (the human body's when None)."""
        dtype = self.dtype
        things, body = things.to(dtype), body.to(dtype)
        build = build_of({} if build is None else {"build": build}, things.shape[0],
                         things.device, dtype)
        context = self.context(memory.to(dtype)) + self.build(build)
        action = action.to(dtype)
        intent = self.copy(action * (1.0 + self.gain(build)))
        null = self.null.to(dtype).expand_as(intent)
        things_with, body_with = self._predict(things, body, context, intent)
        things_without, body_without = self._predict(things, body, context, null)
        return {"things": things_with, "things_null": things_without,
                "body": body_with, "body_null": body_without,
                "control": control(things_with, things_without),
                "body_control": control(body_with, body_without)}


def control(predicted: torch.Tensor, counterfactual: torch.Tensor) -> torch.Tensor:
    """How much of the predicted change is the action's: in [0, 1), per row/thing."""
    apart = (predicted.float() - counterfactual.float()).norm(dim=-1)
    return apart / (apart + counterfactual.float().norm(dim=-1) + 1e-3)


def realized(predicted: torch.Tensor, counterfactual: torch.Tensor,
             actual: torch.Tensor) -> torch.Tensor:
    """How much knowing the action improved the prediction, per row/thing, in [0, 1]."""
    with_action = (predicted.float() - actual.float()).pow(2).mean(dim=-1)
    without = (counterfactual.float() - actual.float()).pow(2).mean(dim=-1)
    return ((without - with_action) / without.clamp_min(1e-8)).clamp(0.0, 1.0)


@torch.no_grad()
def felt_agency(model, outputs: Dict[str, torch.Tensor], copies: torch.Tensor):
    """Predict, before the fact, what each being's action will change (``copies``: the
    efference copies sent, ``[B, E]``). Returns a function of what then happened —
    ``(changes [B, N, C], masks [B, N], body_changes [B, P])`` — giving each being's
    **felt agency**: how much knowing its action improved the prediction of what changed
    (things that changed, and its own body), in [0, 1]."""
    predicted = model.cerebellum.efference(outputs["scene_tokens"], outputs["scene_body_token"],
                                           outputs["memory"], copies.to(outputs["memory"].device),
                                           build=outputs.get("scene_build"))

    def feel(changes, masks, body_changes) -> torch.Tensor:
        # The comparison is the parietal cortex's (``regions/parietal.py``): the cerebellum
        # predicted, the parietal cortex compares the prediction with what was felt.
        parietal = getattr(model, "parietal", None)
        if parietal is not None:
            return parietal.felt_agency(predicted, changes, masks, body_changes).cpu()
        device = predicted["things"].device
        changes, masks = changes.to(device).float(), masks.to(device).float()
        moved = masks * (changes.abs().sum(-1) > 1e-3).float()
        things = realized(predicted["things"], predicted["things_null"], changes)
        body = realized(predicted["body"], predicted["body_null"], body_changes.to(device))
        total = (things * moved).sum(-1) + body
        return (total / (moved.sum(-1) + 1.0)).cpu()

    return feel


def efference_loss(out: Dict[str, torch.Tensor], change: torch.Tensor, mask: torch.Tensor,
                   body_change: torch.Tensor, valid: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Both predictions, scored against what happened (things in view at both ticks).
    ``valid`` ``[B]``: 0 for a being whose body did not do what was sent this tick (a
    robot's safety layer refused or clipped it): its tick is left out."""
    if valid is not None:
        mask = mask.float() * valid.float().unsqueeze(-1)
    weights = mask.float().unsqueeze(-1)
    count = weights.sum().clamp_min(1.0) * change.shape[-1]
    target = change.float().detach()
    things = sum((F.smooth_l1_loss(out[k].float(), target, reduction="none") * weights).sum()
                 / count for k in ("things", "things_null"))
    target = body_change.float().detach()
    if valid is None:
        body = sum(F.smooth_l1_loss(out[k].float(), target) for k in ("body", "body_null"))
    else:
        rows = valid.float().to(target.device)
        body = sum((F.smooth_l1_loss(out[k].float(), target, reduction="none").mean(-1) * rows).sum()
                   / rows.sum().clamp_min(1.0) for k in ("body", "body_null"))
    return 0.5 * (things + body)


class SpeechForward(nn.Module):
    """The cerebellum's forward model of its own voice (round eight): from the efference copy of
    its speech (``senses.speech_copy``: the words its ear's window should hold by its plan, read
    through its own lexicon, and when), the sound it expects to hear of itself, ``[B, D]`` in the
    space of the auditory cortex's pooled output; zero where it is not speaking. The hearing
    pathway takes it away from what it hears (``wiring.discharge``): its own voice, expected, is
    heard as the difference from what it expected; another's, or a double's in its voice, unasked,
    whole. Motor-to-auditory prediction and the suppression of self-generated sound: Houde et al.
    2002, Eliades & Wang 2008; the cerebellum makes the prediction (Knolle et al. 2012: cerebellar
    lesions take away the attenuation of self-made sounds). Live in a new brain (drawn on a
    generator of its own, so every other weight is what it was); zero for a life from before it
    (``checkpoint.QUIET_FOR_A_LIFE``). It learns to predict its own voice where its ear hears it
    (``objective``'s ``speech`` term)."""

    def __init__(self, dim: int, timing: int):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed((torch.initial_seed() + 0x5BEEC) % 2**63)
            self.predict = nn.Linear(int(dim) + int(timing), int(dim))

    def forward(self, words: torch.Tensor, timing: torch.Tensor) -> torch.Tensor:
        """``words`` ``[B, D]`` (the pooled lexicon rows of what it said that the window holds),
        ``timing`` ``[B, len(senses.SPEECH_TIMING)]``: the sound it expects ``[B, D]``, zero where
        ``timing``'s first column (speaking) is 0."""
        dtype = self.predict.weight.dtype
        timing = timing.to(dtype)
        expected = self.predict(torch.cat([words.to(dtype), timing], dim=-1))
        return expected * timing[:, :1]
