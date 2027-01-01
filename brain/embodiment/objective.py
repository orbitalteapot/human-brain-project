"""The motor objective: how a body learns to act, trained beside every other objective.

A stretch of life in a world (``life.py`` records it) is trained exactly as a media
window is — memory carried, the world model's surprise, the self-loop, affect's anchor,
metacognition, curiosity, and whatever else ``LifespanTrainer.media_step`` scores — and
this adds, per moment:

**Actor-critic.** The motor cortex is scored on the action it actually took, by the
return that followed: the reward is the body's (``life.py``: needs reduced — eating
when hungry, sleeping when tired, warmth when cold, pain avoided — and being answered
when it spoke) plus **learning progress** on the consequences of what it did (the
cerebellum's error on that verb, falling: ``brain/curiosity.py``'s measure). The
critic is the baseline and the bootstrap at the end of the stretch. Only actions it
chose itself are credited; a moment the caregiver guided is learned from by imitation.

**Imitation.** While a caregiver guides it (early life, ``caregiver.py``), it is also
trained to give the caregiver's action the probability the caregiver gave it — what a
child's hand being held does.

**The efference copy.** The cerebellum predicts, from the action sent, how each thing in
view and its own body will have changed by the next moment, with and without the action
(``forward.py``) — the sense of agency, learned by being right.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn.functional as F

from world.api import VERBS

from ..curiosity import Curiosity
from ..selfhood import empathy as social                    # friendship
from .forward import efference_loss, realized
from . import wiring

#: The ``world`` keys the brain perceives (the rest are for learning).
INPUTS = ("words", "names", "features", "types", "mask", "faces", "body", "efference",
          "speech", "speech_timing",                    # round eight: the efference copy of its speech
          "interoception", "needs", "build", "depth",   # depth: API 3, a depth sense only
          "bonds", "said", "cues")      # friendship: brain/selfhood/empathy.INPUTS
#: How much learning progress on an action's consequences adds to the reward.
CURIOSITY = 1.0


def window(batch, index: int, device) -> Dict[str, Dict[str, torch.Tensor]]:
    """``Brain.encode``'s ``world`` for moment ``index`` of a recorded stretch, or
    nothing for a batch that was not lived in a world."""
    world = batch.get("world") if isinstance(batch, dict) else None
    if world is None:
        return {}
    return {"world": {k: world[k][:, index].to(device) for k in INPUTS if k in world}}


def perceived_window(model, batch, index: int, device, found: Dict[str, object]
                     ) -> Dict[str, Dict[str, torch.Tensor]]:
    """``window`` as ``model`` perceived that moment (``wiring.believed``: where it is and which way
    it faces by its inner compass, ``found`` the moment's outputs, never its world's), for the world
    model's target; nothing for a batch that was not lived in a world."""
    out = window(batch, index, device)
    if "world" in out:
        out["world"] = wiring.believed(model, out["world"], found)
    return out


def target_tokens(regions, world) -> Dict[str, torch.Tensor]:
    """The scene as the EMA copy perceives it, for the world model's target."""
    if world is None or "scene_cortex" not in regions or "language_cortex" not in regions:
        return {}
    embedding = regions["language_cortex"].embedding
    pad = int(embedding.padding_idx) if embedding.padding_idx is not None else 0
    return wiring.extra(regions["scene_cortex"](world, embedding, pad=pad))


def _curiosity(trainer) -> Curiosity:
    found = getattr(trainer, "_embodied_curiosity", None)
    if found is None:
        found = Curiosity()
        trainer._embodied_curiosity = found
    return found


def _error(prediction: Dict[str, torch.Tensor], change, mask, body_change) -> torch.Tensor:
    """Per row: the with-action prediction's error over things in view and the body."""
    weights = mask.float()
    things = ((prediction["things"].float() - change.float()).pow(2).mean(-1) * weights
              ).sum(-1) / weights.sum(-1).clamp_min(1.0)
    body = (prediction["body"].float() - body_change.float()).pow(2).mean(-1)
    return things + body


def _imitation(moments, verbs: torch.Tensor, guided: torch.Tensor) -> torch.Tensor:
    """Copying the caregiver, each part of its action in turn. Its verbs are balanced:
    most of what a caregiver does is walk, and the one moment it eats would otherwise
    be outvoted by every step that led there."""
    present = guided.float() > 0
    counts = torch.bincount(verbs[present].reshape(-1), minlength=len(VERBS)).float()
    kinds = float((counts > 0).sum().clamp_min(1.0))
    weight_of = torch.where(counts > 0, counts.sum() / (kinds * counts.clamp_min(1.0)),
                            torch.zeros_like(counts))
    total, count = 0.0, 0.0
    for t, (parts, mask) in enumerate(moments):
        weights = weight_of.to(mask.device)[verbs[:, t]] * mask
        others = parts["move"] + parts["target"] + parts["speak"]
        total = total - (others * mask).sum() - (parts["verb"] * weights).sum()
        count = count + float(mask.sum())
    return total / max(count, 1.0)


def _striatum(trainer, states, world, returns: torch.Tensor, metrics: Dict[str, float]):
    """The striatum's values of the body's options taught by dopamine: for every moment, the value
    of the option the body went for (``striatal_values``, ``Brain.encode``: the motor cortex's
    target, its own or the caregiver's) moved toward what going for it was then worth (the return,
    as the motor critic's), by the VTA's error (``VentralTegmental.teach``) — a semi-gradient
    temporal-difference step (Sutton & Barto 2018, ch. 9) whose error is dopamine's (Schultz,
    Dayan & Montague 1997). None when the brain gives no values (no basal ganglia option values).
    Its error per moment is kept as ``trainer.striatal_error`` ``[B, L]`` (squared), and on the
    values' differences from their mean as ``striatal_values_error``, for the lesion study's
    ``learning`` probe."""
    model = trainer.model
    found = [state.get("striatal_values") for state in states]
    if any(v is None for v in found) or getattr(model, "vta", None) is None:
        return None
    taken = world["target"].long()
    if "own" in world and "guide_target" in world:
        # The option the body went for is the one sent: the caregiver's where its lead was the
        # action carried out (``own`` 0), so the return it brought is credited to that option.
        taken = torch.where(world["own"].bool(), taken, world["guide_target"].long())
    values = torch.stack([v.gather(1, taken[:, t:t + 1].clamp(0, v.shape[1] - 1)).squeeze(1)
                          for t, v in enumerate(found)], dim=1).float()
    error = model.vta.teach(returns, values).reshape(values.shape)
    trainer.striatal_error = (returns.detach().float() - values.detach()).pow(2)
    # The same on the values' differences from their mean over the stretch: what a constant
    # teaching signal, shifting every value alike, could not lower.
    trainer.striatal_values_error = ((returns.detach().float() - returns.detach().float().mean())
                                     - (values.detach() - values.detach().mean())).pow(2)
    trainer.striatal_taken = (values.detach(), returns.detach().float())
    metrics["striatum_error"] = float(trainer.striatal_error.mean())
    metrics["dopamine_teaching"] = float(error.detach().abs().mean())
    return -(error.detach() * values).mean()


def _own_voice(states, batch, device, metrics: Dict[str, float]) -> Optional[torch.Tensor]:
    """The cerebellum's forward model of its own voice against the sound it heard (round eight):
    where it was speaking by its plan and its ear's window held sound, the sound it expected
    (``expected_sound``, ``forward.SpeechForward``) against the auditory cortex's pooled output as
    it came (``heard_sound``, taking no gradient here); smooth L1, the mean over those moments.
    None where there were none (a world with no voices, as the lesion study's rooms are)."""
    present = batch.get("audio_present") if isinstance(batch, dict) else None
    world = batch.get("world") if isinstance(batch, dict) else None
    if present is None or not isinstance(world, dict) or "speech_timing" not in world:
        return None
    errors = []
    for t, state in enumerate(states):
        expected, heard = state.get("expected_sound"), state.get("heard_sound")
        if expected is None or heard is None:
            continue
        rows = (world["speech_timing"][:, t, 0].to(device) > 0) & present[:, t].to(device).bool()
        if bool(rows.any()):
            errors.append(F.smooth_l1_loss(expected[rows].float(), heard[rows].detach().float()))
    if not errors:
        return None
    loss = torch.stack(errors).mean()
    metrics["own_voice_forward"] = float(loss.detach())
    return loss


def objective(trainer, states, batch, metrics: Dict[str, float], terms: Optional[Dict[str, torch.Tensor]] = None):
    """The motor, imitation and efference terms for a recorded stretch of life; zero
    (a float) for any other batch or a brain without a body. ``terms``: when given, each
    weighted term is put in it by name (``motor``, ``efference``, ``empathy``,
    ``imitation``) as well, for a trainer that sums, scales or audits them apart."""
    from ..regions.motor_cortex import Choice, entropy, log_prob, log_prob_parts

    world = batch.get("world") if isinstance(batch, dict) else None
    model = trainer.model
    if world is None or getattr(model, "motor_cortex", None) is None:
        return 0.0
    cfg, device = trainer.cfg, trainer.device
    world = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in world.items()}
    length = len(states)
    curiosity = _curiosity(trainer)

    log_probs, values, entropies, imitations, efferences, progress, agency = [], [], [], [], [], [], []
    for t in range(length):
        state = states[t]
        out = model.motor_cortex(state, target=world["target"][:, t])
        taken = Choice(raw=world["raw"][:, t], verb=world["verb"][:, t],
                       target=world["target"][:, t], speak=world["speak"][:, t])
        log_probs.append(log_prob(out, taken))
        values.append(out["value"])
        entropies.append(entropy(out))

        guided = world["guided"][:, t].float()
        if float(guided.sum()) > 0:
            led = model.motor_cortex(state, target=world["guide_target"][:, t])
            shown = Choice(raw=world["guide_raw"][:, t], verb=world["guide_verb"][:, t],
                           target=world["guide_target"][:, t], speak=world["guide_speak"][:, t])
            imitations.append((log_prob_parts(led, shown), guided))

        predicted = model.cerebellum.efference(state["scene_tokens"], state["scene_body_token"],
                                               state["memory"], world["action"][:, t],
                                               build=state.get("scene_build"))
        change, mask = world["change"][:, t], world["change_mask"][:, t]
        valid = world["efference_ok"][:, t] if "efference_ok" in world else None   # robot: not clipped
        efferences.append(efference_loss(predicted, change, mask, world["body_change"][:, t], valid))
        with torch.no_grad():
            errors = _error(predicted, change, mask, world["body_change"][:, t])
            row_progress = [curiosity.observe(f"world:{VERBS[int(v)]}", float(e))
                            for v, e in zip(world["verb"][:, t].tolist(), errors.tolist())]
            progress.append(torch.tensor(row_progress, device=device))
            felt = realized(predicted["things"], predicted["things_null"], change)
            agency.append(float((felt * mask).sum() / mask.sum().clamp_min(1.0)))

    log_probs, values = torch.stack(log_probs, 1), torch.stack(values, 1)
    entropies = torch.stack(entropies, 1)
    with torch.no_grad():
        rewards = world["reward"].float() + CURIOSITY * torch.stack(progress, 1)
        felt_for = social.empathic_reward(states, world)          # friendship: by closeness
        if felt_for is not None:
            rewards = rewards + felt_for.to(rewards.device)
        returns = torch.zeros_like(rewards)
        following = world["bootstrap"].float()
        for t in reversed(range(length)):
            following = rewards[:, t] + cfg.motor_discount * following
            returns[:, t] = following
        advantage = returns - values.detach()
        if advantage.numel() > 1:
            advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-6)
    own = world["own"].float()
    chosen = own.sum().clamp_min(1.0)
    policy = -(log_probs * advantage * own).sum() / chosen
    value = F.smooth_l1_loss(values, returns)
    spread = (entropies * own).sum() / chosen
    motor = policy + 0.5 * value - cfg.motor_entropy * spread
    efference = torch.stack(efferences).mean()
    parts = {"motor": cfg.motor_weight * motor, "efference": cfg.efference_weight * efference}
    total = parts["motor"] + parts["efference"]
    striatum = _striatum(trainer, states, world, returns, metrics)
    if striatum is not None:
        parts["striatum"] = cfg.striatum_weight * striatum
        total = total + parts["striatum"]
    voice = _own_voice(states, batch, device, metrics)                   # round eight: its own voice
    if voice is not None:
        parts["speech"] = cfg.efference_weight * voice
        total = total + parts["speech"]
    feeling = social.objective(trainer, states, world, metrics)         # friendship
    if torch.is_tensor(feeling):
        parts["empathy"] = feeling
    total = total + feeling
    if imitations:
        imitation = _imitation(imitations, world["guide_verb"], world["guided"])
        parts["imitation"] = cfg.imitation_weight * imitation
        total = total + parts["imitation"]
        metrics["imitation"] = float(imitation.detach())
    if terms is not None:
        terms.update(parts)
    metrics.update({
        "motor_policy": float(policy.detach()), "motor_value": float(value.detach()),
        "motor_entropy": float(spread.detach()), "efference": float(efference.detach()),
        "world_reward": float(world["reward"].float().mean()),
        "agency": sum(agency) / max(len(agency), 1),
    })
    return total
