"""What its choices of what to do with its mind bring, in a lived stretch of training.

The basal ganglia choose, every moment, among eight things to do with its mind
(``regions/basal_ganglia.ACTIONS``): attend, ask, consult, use a tool, read, replay, report,
think. In a conversation each has a consequence; in the training rooms none had any, so the
policy's only training signal was one number per step, the same for every action, and it
stayed flat (its top action 0.14 of the probability where an even choice is 0.125). Here, in a
stretch of life (``life.Life.rollout``), the action is drawn from its policy and has the
consequence it has in life, the next moment:

=========  ==============================================================================
ask        it asks in its own words, if it has any (nothing is put in its mouth): whoever
           is near hears them and answers, as Ada answers anything said to her (and being
           answered is rewarded, ``life.ANSWERED``); with no words it asks nothing aloud
read       a page: the next moment's words are a line of a book (``PAGES``)
replay     an episode comes back: the next moment's words are what it said or heard in one
           it kept (``EpisodicStore``), when it has kept any
consult    advice: the next moment's words are what a helper would tell it about what it needs
           and what in view meets it (``advice``)
think      the default mode runs at its full strength the next moment (its gain reads the
           choice: ``DefaultMode.gain``)
attend     the senses' relay opens as its gate learns to for what it chose
           (``Thalamus.gains``: the cortico-basal ganglia-thalamo-cortical loop)
report     nothing more than ending its deliberation, as in life
use_tool   no instrument in a room: never drawn here
=========  ==============================================================================

**Where the choice pays** (``situation``, ``paid``). Most moments in a room are the same whatever
it does with its mind, so the policy had nothing to learn from. Some now are not, as in its life:
a moment brings one of four situations, said in its words, and only one action meets it —

=========  =================================================  ==========================
situation  what it hears                                      what meets it
=========  =================================================  ==========================
question   someone asks what the thing in view is called     asking (someone answers)
passage    a page is held out to it                           reading it
memory     someone asks where it left the thing it saw        replaying an episode kept
problem    a puzzle is put to it                              thinking it over
=========  =================================================  ==========================

The action that meets it earns ``PAID``; any other earns nothing. A question with no one in view
to answer, or a memory with nothing kept, pays nothing. It is the policy's own reward (``world``'s
``epistemic_reward``), apart from the body's: what the body's aim learns from is what the body
did.

What it chose reaches the next moment as chosen (``carry``: the choice the thalamus and the
default mode read is the one drawn, not the distribution it was drawn from), and the stretch's
reward — its body's needs met, being answered, learning progress — is what the striatum's value
and the policy learn from, by dopamine's error (``LifespanTrainer._policy_loss``).
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional, Sequence

import torch

from ..regions.basal_ganglia import ACTIONS

#: What it reads when it chooses to read.
PAGES = ("the fox ran over the hill", "a cup of tea sat on the table", "the rain fell all night",
         "she opened the door and smiled", "seven birds sat on the wire", "the apple was red and sweet",
         "the clock struck nine", "a small boat sailed away")
#: Never drawn in a room: no instrument there.
UNAVAILABLE = ("use_tool",)
#: The situations a moment can bring, what it hears, and the action that meets each.
SITUATIONS = {"question": ("what is that called?", "ask"), "passage": ("here, read this page", "read"),
              "memory": ("where did you leave it?", "replay"), "problem": ("what comes after two, three?", "think")}
#: How often a quiet moment brings one.
SITUATION_RATE = 1.0
#: What meeting it earns, beside the moment's other reward (being answered earns 0.5, eating
#: when hungry up to 3).
PAID = 0.5


def _someone(being) -> bool:
    """Whether someone is in view of ``being`` to answer it."""
    observation = getattr(being, "observation", None)
    return observation is not None and any(seen.kind == "person" and not seen.reflection
                                           for seen in observation.seen)


def situation(rng, beings: Sequence, silent: Optional[Sequence[bool]] = None) -> List[Optional[str]]:
    """Each being's situation this moment (``SITUATIONS``' keys), or None; only in a moment it
    heard nothing else (``silent``), so its question never talks over what was said. A question
    only with someone in view: alone, nothing it hears asks it anything, and asking could not be
    answered (a question that pays only sometimes, by who happens to be there, taught nothing:
    asking stayed at 0.03)."""
    names = list(SITUATIONS)
    out = []
    for row, being in enumerate(beings):
        drawn = rng.choice(names) if rng.random() < SITUATION_RATE else None
        if drawn == "question" and not _someone(being):
            drawn = None
        out.append(drawn if silent is None or silent[row] else None)
    return out


def heard(situations: Sequence[Optional[str]]) -> Dict[int, str]:
    """``{row: text}``: what each being hears of its situation."""
    return {row: SITUATIONS[name][0] for row, name in enumerate(situations) if name is not None}


def paid(situations: Sequence[Optional[str]], choice: torch.Tensor, beings: Sequence, episodic) -> List[float]:
    """What each being's choice earned in its situation: ``PAID`` when it met it (a question only
    with someone in view to answer it, a memory only with an episode kept to bring back), else 0."""
    kept = episodic is not None and len(episodic) > 0
    out = []
    for row, name in enumerate(situations):
        if name is None or ACTIONS[int(choice[row])] != SITUATIONS[name][1]:
            out.append(0.0)
            continue
        if (name == "question" and not _someone(beings[row])) or (name == "memory" and not kept):
            out.append(0.0)
        else:
            out.append(PAID)
    return out


def choose(outputs: Dict[str, torch.Tensor], generator: torch.Generator) -> torch.Tensor:
    """``[B]``: what it does with its mind this moment, drawn from its policy (``outputs["policy"]``'s
    probabilities, at a temperature of one), never an action unavailable in a room. The lived
    policy loss scores the choice under this same distribution (``LifespanTrainer._policy_loss``):
    scored under another, its gradient is not the gradient of what was drawn."""
    probabilities = outputs["policy"]["probabilities"].detach().float().cpu().clone()
    for name in UNAVAILABLE:
        probabilities[:, ACTIONS.index(name)] = 0.0
    probabilities = probabilities / probabilities.sum(-1, keepdim=True).clamp_min(1e-12)
    return torch.multinomial(probabilities, 1, generator=generator).squeeze(-1)


def carry(previous: Optional[Dict[str, torch.Tensor]], choice: torch.Tensor) -> Optional[Dict[str, torch.Tensor]]:
    """``previous`` (a moment's ``sources``) with the choice the next moment reads being the one drawn
    (one-hot), not the distribution it was drawn from."""
    if previous is None or "anatomy.choice" not in previous:
        return previous
    current = previous["anatomy.choice"]
    chosen = torch.zeros_like(current)
    chosen[torch.arange(chosen.shape[0]), choice.to(chosen.device)] = 1.0
    return {**previous, "anatomy.choice": chosen}


def ask(actions: List, choice: torch.Tensor) -> List:
    """Each being's action as it chose it: where it chose to ask, its question is whatever its own
    speech says this moment (``action.say``), and nothing when it says nothing. No ready-made
    question ("what is that?") is put in its mouth; ``choice`` is read only to keep the call's
    shape (the choice itself is paid by ``paid``)."""
    del choice
    return actions


def advice(observation) -> str:
    """What a helper would tell it: its most pressing need and what in view meets it."""
    from .caregiver import BED, FOOD, WARMTH
    from .senses import needs

    need = needs(observation.body)
    pressing = max(("hunger", "fatigue", "cold"), key=lambda k: need[k])
    if need[pressing] < 0.3:
        return "you are fine, look around"
    kinds = {"hunger": FOOD, "fatigue": BED, "cold": WARMTH}[pressing]
    seen = [s for s in observation.seen if s.kind in kinds and not s.reflection]
    what = {"hunger": "hungry", "fatigue": "tired", "cold": "cold"}[pressing]
    if seen:
        return f"you are {what}, go to the {min(seen, key=lambda s: s.distance).kind}"
    return f"you are {what}, look for the {kinds[0]}"


def words(last: Optional[torch.Tensor], beings: Sequence, episodic, rng: random.Random) -> Dict[int, str]:
    """``{row: text}``: what reading, replaying or consulting last moment brings to each being's words
    this moment (rows that chose otherwise are left out)."""
    if last is None:
        return {}
    out: Dict[int, str] = {}
    kept = list(episodic.recent(32)) if episodic is not None and len(episodic) else []
    for row, being in enumerate(beings):
        action = ACTIONS[int(last[row])]
        if action == "read":
            out[row] = rng.choice(PAGES)
        elif action == "consult" and being.observation is not None:
            out[row] = advice(being.observation)
        elif action == "replay" and kept:
            text = getattr(rng.choice(kept), "text", "") or ""
            if text.strip():
                out[row] = text
    return out


#: Fewest free tokens a moment's words must leave for what its mind brings to join them.
ROOM = 4


def quiet(tokens: torch.Tensor, pad: int, brought: Optional[Dict[int, str]] = None) -> List[bool]:
    """Per row of ``tokens`` ``[B, L]``: whether it heard nothing this moment, neither said to it
    nor brought by its own mind (``brought``: ``words``' rows). A situation comes only to a quiet
    one, so it never takes the place of the page it chose to read, the advice it asked for or the
    episode it replayed."""
    brought = brought or {}
    return [bool(row.eq(pad).all()) and index not in brought for index, row in enumerate(tokens)]


def rewrite(tokens: torch.Tensor, said: Dict[int, str], tokenizer) -> torch.Tensor:
    """``tokens`` ``[B, L]`` with each row of ``said``'s text after the words the moment already
    brought, encoded the same way: what its mind brings joins what it heard, never in its place
    (a page in place of what Ada said took away the words its reading of her feelings, and its
    readout, learn from). A row whose words leave fewer than ``ROOM`` tokens free gets nothing."""
    if not said:
        return tokens
    tokens = tokens.clone()
    pad = int(getattr(tokenizer, "pad_id", 0))
    for row, text in said.items():
        used = int(tokens[row].ne(pad).sum())
        free = tokens.shape[1] - used
        if free < ROOM:
            continue
        added = tokenizer.encode(text if used == 0 else " " + text).to(tokens.device, tokens.dtype)
        added = added[added.ne(pad)][:free]
        tokens[row, used:used + added.numel()] = added
    return tokens
