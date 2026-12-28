"""Who is here, as it feels about them; how they feel; and their feelings mattering to it.

Three pieces of friendship above obedience (``docs/friendship.md``) that live inside the
brain of a being with a body (the ``scene`` modality; any other brain gets none of them
and is made exactly as before):

**Bonds enter the brain** (``SocialCortex.bond``). Each person it sees or hears is a
scene token (``brain/embodiment/scene.py``); that token now also carries its bond with
them (``bonds.BOND_FEATURES``: known, warmth, trust, familiarity, hurt, care), through a
learned projection added to the token before the workspace. The projection starts at
zero, so a brain from before perceives exactly as it did; it learns from every loss the
workspace serves (the motor policy, the world model, the self-loop). So everything it
chooses from the workspace — how it moves, whom it goes to, what it says — can depend on
who is there and how it feels about them.

**Reading how someone feels** (the temporoparietal junction's ``feeling``,
``brain/regions/temporoparietal.py``: reading another's state is that region's job, the
bond's value is this one's; it was this cortex's until the anatomy split them). From what it perceives of a
person — the workspace's token of them (where they are, how they stand and move, what
they hold), the words they just said (read through its own lexicon, as it reads all
words) and the cues their face and voice give (``CUES``: an expression, a laugh, a sigh,
a sob, a raised voice) — it estimates their valence (-1 .. 1). It is trained in the
simulation, where how each simulated person feels is known (``world/moods.py``; a world's
``moods()``), and nowhere else: with real people the estimate is all it has, carried over
from what it learned of the simulated ones.

**Empathy by closeness** (``empathic_reward``, the owner's decision). When someone it
cares about feels better, that is good for it; when they feel worse, bad: the reward is
``EMPATHY x care(person) x change in their estimated valence`` over a moment, summed over
the people present, added to the body's reward (``objective.py``) and, in conversation,
to the Mind's (``brain/agency/mind.py``). ``care`` is the bond's (``bonds.py``):
proportional to closeness, zero for a stranger and for someone who hurt it. Helping a
friend feels good because the friend's feeling better matters to it — there is no
reward for helping, for doing what was asked, or for agreeing, anywhere.

No external services; nothing here reaches the network.
"""

from __future__ import annotations

import math
import zlib
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn

from .bonds import BOND_FEATURES, Friendship, friendship_of

#: What a person shows of how they feel, per scene token (``cues_of``).
CUES = ("smiling", "neutral_face", "frowning", "crying", "laughing", "sighing", "sobbing",
        "speaking", "raised_voice")
#: Weight of the reward for a change in how the people it cares about feel.
EMPATHY = 2.0
#: Weight of learning to read feelings, beside the motor objective.
FEELING_WEIGHT = 0.5
#: How much a change in how the people it cares about feel counts as things going well
#: or badly for it in the self-loop's appraisal (``InteractionSession.perceive``).
FELT_FOR_OTHERS = 0.05
#: The ``world`` keys the brain perceives (added to ``objective.INPUTS``).
INPUTS = ("bonds", "said", "cues")
#: Words of what someone said, per token.
SAID_TOKENS = 32


def person_id(key: str) -> int:
    """A stable positive id for a person key (0 means nobody)."""
    return (zlib.crc32(str(key).encode("utf-8")) & 0x7FFFFFFF) or 1


class SocialCortex(nn.Module):
    """The bond added to a person's token: what each person is to it (orbitofrontal and
    ventromedial prefrontal value of a person, docs/brain-anatomy.md). Reading how they feel
    is the temporoparietal junction's (``brain/regions/temporoparietal.py``)."""

    def __init__(self, cfg):
        super().__init__()
        dim = int(cfg.model_dim)
        # Zero at birth: the person's token is the scene's own until it learns. No random
        # draws: every other region of a brain made with this one is initialised as without it.
        self.bond = nn.Parameter(torch.zeros(len(BOND_FEATURES), dim))

    @property
    def dtype(self) -> torch.dtype:
        """The precision the region's weights are held at."""
        return self.bond.dtype

    def bond_tokens(self, bonds: torch.Tensor) -> torch.Tensor:
        """``[B, N, len(BOND_FEATURES)]`` -> ``[B, N, D]``, zero where nobody is known."""
        return bonds.to(self.dtype) @ self.bond



# ------------------------------------------------------------------ in the brain
def build(brain, cfg) -> None:
    """A brain with a body gets a social cortex (``brain.social``); any other gets none."""
    from .. import modalities

    brain.social = SocialCortex(cfg) if modalities.embodied(cfg) else None


def sense(brain, scene: Optional[Dict[str, torch.Tensor]], world) -> Optional[Dict[str, torch.Tensor]]:
    """The scene with each person's bond added to their token (``Brain.encode``, after
    the scene cortex). Unchanged without a social cortex, a scene or bonds."""
    social = getattr(brain, "social", None)
    if social is None or scene is None or not isinstance(world, dict) or "bonds" not in world:
        return scene
    tokens = scene["tokens"]
    delta = social.bond_tokens(world["bonds"].to(tokens.device)).to(tokens.dtype)
    tokens = tokens + delta
    count = tokens.shape[1]
    workspace = torch.cat([tokens, scene["workspace"][:, count:]], dim=1)
    weights = (~scene["padding"]).to(workspace.dtype).unsqueeze(-1)
    latent = (workspace * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
    return {**scene, "tokens": tokens, "workspace": workspace, "latent": latent}


def finish(brain, output: Dict[str, torch.Tensor], world) -> None:
    """``output["other_valence"]``: how it reads each scene token's person as feeling,
    ``[B, N]`` (meaningful where the token is a person or a voice); and beside it what the
    amygdala's lateral nucleus takes in of each of them (``Amygdala.weigh``): the cues of their
    face and voice as perceived (``other_cues``, ``[B, N, len(CUES)]``) and which tokens are
    people (``other_present``, ``[B, N]``: a face or a voice perceived on it)."""
    reader = getattr(brain, "temporoparietal", None)
    if reader is None or not hasattr(reader, "feeling") or not isinstance(world, dict) \
            or "scene_things" not in output:
        return
    if "said" not in world or "cues" not in world:
        return
    from ..embodiment.scene import pool_words

    lexicon = brain.language_cortex.embedding
    pad = int(lexicon.padding_idx) if lexicon.padding_idx is not None else 0
    tokens = output["scene_things"]
    words = pool_words(lexicon, world["said"].to(tokens.device), pad)
    cues = world["cues"].to(tokens.device)
    output["other_valence"] = reader.read(tokens, words, cues)
    output["other_cues"] = cues
    output["other_present"] = cues.abs().sum(-1) > 0


# ------------------------------------------------------------------ what it perceives
def cues_of(obs, seen=None, heard=None) -> List[float]:
    """``CUES`` for one person: their face (``Seen.state["expression"]``), a laugh, sigh
    or sob heard from their direction, whether they are speaking, a raised voice."""
    out = [0.0] * len(CUES)
    bearing = distance = None
    if seen is not None:
        state = seen.state or {}
        face = str(state.get("expression", "") or "")
        index = {"smiling": 0, "neutral": 1, "frowning": 2, "crying": 3}.get(face)
        if index is not None:
            out[index] = 1.0
        if state.get("speaking"):
            out[CUES.index("speaking")] = 1.0
        bearing, distance = float(seen.bearing), float(seen.distance)
    if heard is not None:
        out[CUES.index("speaking")] = 1.0
        loud = float(heard.loudness or 0.0) * (1.0 + float(heard.distance or 0.0)) - 1.0
        out[CUES.index("raised_voice")] = max(0.0, min(1.0, loud))
        if bearing is None:
            bearing, distance = float(heard.bearing), float(heard.distance)
    if bearing is not None:
        for sound in getattr(obs, "sounds", []) or []:
            name = {"laugh": "laughing", "sigh": "sighing", "sob": "sobbing"}.get(sound.kind)
            if name is None:
                continue
            turn = abs((float(sound.bearing) - bearing + math.pi) % (2 * math.pi) - math.pi)
            if turn <= 0.5 and abs(float(sound.distance) - (distance or 0.0)) <= 1.5:
                out[CUES.index(name)] = 1.0
    return out


def _truth(being) -> Dict[str, float]:
    """The world's truth about how each person feels, where it has one (simulations)."""
    moods = getattr(getattr(being, "world", None), "moods", None)
    if not callable(moods):
        return {}
    try:
        return {str(k): float(v) for k, v in (moods(getattr(being, "name", None)) or {}).items()}
    except Exception:  # noqa: BLE001 — a world without the truth trains nothing here
        return {}


def stack(moments: Sequence, beings: Sequence, tokenizer, cfg,
          friendships: Optional[Sequence[Friendship]] = None) -> Dict[str, torch.Tensor]:
    """The social part of the brain's ``world`` input for one moment of ``B`` beings,
    beside ``senses.stack``: per scene token, the bond (``bonds``), what that person said
    (``said``), their cues (``cues``), who they are (``who``, for matching a person from
    one moment to the next) and — in a simulation — how they truly feel (``mood``,
    ``mood_mask``: for learning to read it, never perceived)."""
    count = int(cfg.scene_objects)
    batch = len(moments)
    pad = tokenizer.pad_id if hasattr(tokenizer, "pad_id") else 0
    bonds = torch.zeros(batch, count, len(BOND_FEATURES))
    said = torch.full((batch, count, SAID_TOKENS), pad, dtype=torch.long)
    cues = torch.zeros(batch, count, len(CUES))
    who = torch.zeros(batch, count, dtype=torch.long)
    mood = torch.zeros(batch, count)
    mask = torch.zeros(batch, count)
    for row, moment in enumerate(moments):
        being = beings[row] if row < len(beings) else None
        friendship = (friendships[row] if friendships is not None
                      else friendship_of(being) if being is not None else Friendship())
        obs = moment.observation
        seen_by_id = {s.id: s for s in getattr(obs, "seen", []) or [] if not s.reflection}
        lines = [h for h in getattr(obs, "heard", []) or []
                 if h.text and not h.own and h.speaker not in ("film",)]
        truth = _truth(being) if being is not None else {}
        # The perceiver's voice tokens are its first three lines heard, in order (its own
        # voice and a film's included: those carry nothing here).
        voices = iter(list(getattr(obs, "heard", []) or [])[:3])
        for index, token in enumerate(moment.tokens[:count]):
            seen = heard = None
            if token.type == "thing" and token.kind == "person" and token.id in seen_by_id:
                seen = seen_by_id[token.id]
                name, track = seen.name, seen.id
                heard = next((h for h in lines if name and h.speaker == name), None)
            elif token.type == "voice":
                heard = next(voices, None)
                if heard is None or heard.own or not heard.text or heard.speaker in ("film",):
                    continue
                name, track = heard.speaker, ""
                seen = next((s for s in seen_by_id.values()
                             if s.kind == "person" and name and s.name == name), None)
            else:
                continue
            key, _ = friendship.key_of(name, track)
            if not key:
                continue
            bonds[row, index] = torch.tensor(friendship.bonds.features(key))
            who[row, index] = person_id(key)
            cues[row, index] = torch.tensor(cues_of(obs, seen, heard))
            if heard is not None:
                said[row, index] = tokenizer.encode(str(heard.text), max_tokens=SAID_TOKENS)
            for look in (track, name, key):
                if look and look in truth:
                    mood[row, index], mask[row, index] = truth[look], 1.0
                    break
    return {"bonds": bonds, "said": said, "cues": cues, "who": who, "mood": mood,
            "mood_mask": mask}


# ------------------------------------------------------------------ learning
def feeling_loss(states, world) -> Optional[torch.Tensor]:
    """How wrong its reading of people's feelings was, where the world knows them."""
    if not isinstance(world, dict) or "mood" not in world or "mood_mask" not in world:
        return None
    total, count = None, 0.0
    for t, state in enumerate(states):
        estimate = state.get("other_valence")
        if estimate is None:
            continue
        mask = world["mood_mask"][:, t].to(estimate.device).float()
        if float(mask.sum()) <= 0:
            continue
        truth = world["mood"][:, t].to(estimate.device).float()
        term = ((estimate.float() - truth) ** 2 * mask).sum()
        total = term if total is None else total + term
        count += float(mask.sum())
    return None if total is None else total / max(count, 1.0)


@torch.no_grad()
def empathic_reward(states, world) -> Optional[torch.Tensor]:
    """``[B, L]``: per moment, ``EMPATHY x care x`` the change in each present person's
    estimated valence by the next moment (the same person, by ``who``), summed over them.
    None when nothing here can be read."""
    if not isinstance(world, dict) or "who" not in world or "bonds" not in world:
        return None
    estimates = [state.get("other_valence") for state in states]
    if not estimates or any(e is None for e in estimates):
        return None
    care_index = BOND_FEATURES.index("care")
    who = world["who"]
    batch, length = who.shape[0], len(states)
    reward = torch.zeros(batch, length)
    for t in range(length - 1):
        now, later = estimates[t].float().cpu(), estimates[t + 1].float().cpu()
        ids_now, ids_later = who[:, t].cpu(), who[:, t + 1].cpu()
        care = world["bonds"][:, t, :, care_index].float().cpu()
        for b in range(batch):
            for n in range(ids_now.shape[1]):
                person = int(ids_now[b, n])
                if person == 0 or float(care[b, n]) <= 0:
                    continue
                match = (ids_later[b] == person).nonzero()
                if len(match) == 0:
                    continue
                change = float(later[b, int(match[0])] - now[b, n])
                reward[b, t] += EMPATHY * float(care[b, n]) * change
    return reward


def objective(trainer, states, world, metrics: Dict[str, float]):
    """Learning to read feelings (zero, a float, when nothing here can be learned)."""
    if getattr(trainer.model, "social", None) is None:
        return 0.0
    loss = feeling_loss(states, world)
    if loss is None:
        return 0.0
    metrics["feeling"] = float(loss.detach())
    return FEELING_WEIGHT * loss


# ------------------------------------------------------------------ live
def estimate_of(outputs, world, key: str) -> Optional[float]:
    """Its current reading of how the person ``key`` feels, from a moment's ``outputs``
    and the ``world`` it was perceived with, or None if they are not perceived."""
    if not outputs or not isinstance(world, dict) or "other_valence" not in outputs or "who" not in world:
        return None
    ids = world["who"][0].tolist()
    target = person_id(key)
    if target not in ids:
        return None
    return float(outputs["other_valence"][0, ids.index(target)].detach().float())


def felt_for_others(outputs, world) -> float:
    """How the people it cares about seem to feel, care-weighted: each person's estimated
    valence counted by how much it cares about them (``care``, 0 .. 1), summed over the
    people perceived and kept within -1 .. 1 (0 when no one it cares about is there). A
    stranger's distress barely registers, a close friend's counts almost fully, and two
    friends' add up — person by person as the empathic reward counts a change, so the
    change of this over a moment is that reward without ``EMPATHY`` (until it saturates)."""
    if not outputs or not isinstance(world, dict) or "other_valence" not in outputs:
        return 0.0
    care = world["bonds"][0, :, BOND_FEATURES.index("care")].float().cpu()
    estimate = outputs["other_valence"][0].detach().float().cpu()
    if float(care.sum()) <= 1e-6:
        return 0.0
    return max(-1.0, min(1.0, float((care * estimate).sum())))
