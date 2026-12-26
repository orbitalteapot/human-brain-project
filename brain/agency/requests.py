"""Requests are choices: help now, later, or not — weighed against its own needs and wants.

Friendship above obedience (the owner's decision, ``docs/friendship.md``): every request
addressed to it is a choice it may decline, and declining is never punished. Nothing
here, and nothing anywhere in its rewards, pays it for doing what it is asked or for
agreeing. It helps because helping someone it cares about makes them feel better and
that matters to it (``brain/selfhood/empathy.py``: empathy by closeness), and it weighs
that against what helping would cost it now and what it would rather be doing.

**Detecting a request** (``detect``): a line addressed to it (``embodiment/addressee.py``
chose it) that asks it to do something — "can you / could you / would you / will you
...", "please ...", "I need you to ...", "would you mind ...", or an imperative at the
start ("bring me the cup", "Nova, open the box"). What it asks for is read into a
``Request``: physical (``bring``, ``open``, ``come``, ``wave``, ...: a world verb and a
thing), together (``watch``/``play``/``read`` with them) or talk (``tell``, ``sing``,
``count``...), with an effort.

**Weighing it** (``Requests.weigh``), from what it measures in itself (``Situation``):

==============  =================================================================
``empathic``    ``EMPATHY x care(them) x`` the change in their wellbeing it expects
                helping to bring (learned per kind of request from what it saw
                happen after it helped; a prior until then)
``shared``      it wants to do this anyway (they invite it to the activity it is
                doing or wants)
``cost``        effort x (a base cost + fatigue, hunger, pain and cold, each
                weighted): what doing it now would cost its body
``interrupt``   how absorbed it is in what it is doing now (an activity it is
                learning from, a goal it is pursuing), unless the request is that
==============  =================================================================

``help = empathic + shared - cost - interrupt``; ``later = LATER x (empathic + shared) -
base cost - LATER_FRICTION`` (it keeps the request and does it when what stood in the
way has passed); ``decline = 0`` (it carries on with its own thing). It chooses by a
softmax over the three at a temperature its affect sets (``Situation.temperature``) —
a choice, not a rule. Its **reason** is the term that weighed most against helping, in
its own words from measured values ("I'm tired", "I'd rather keep watching the film",
"I don't know you well yet"); with ``later`` also when ("when I've rested").

**Learning** (``outcome``): after it helped, how the person's estimated wellbeing
changed updates what it expects helping that kind of request to do; how its own body
fared updates what it expects it to cost. Its choices change because of what helping
did, for them and for it — never because it complied.

**Its own initiative** (``propose``): when it feels well enough, wants something (an
activity, its goal), and someone it cares about is there, it proposes things itself
("Do you want to watch the film with me, Marit?").

**Physical help** (``Errand``): a choice to help with something physical becomes its own
errand, carried out by its skills (go to the thing, take it, bring it), like a hand
guiding its body — the motor cortex learns from it by imitation, as from a caregiver's
hand, and from the empathic reward when it does such things on its own. The robot
body's hard safety layer (``world/robot/safety.py``) applies whatever it chooses and
for whomever: friendship never overrides it.
"""

from __future__ import annotations

import math
import random
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

#: Who asks: requests of each kind, and the world verb and effort each implies.
PHYSICAL: Dict[str, Tuple[str, float]] = {
    "bring": ("bring", 0.6), "fetch": ("bring", 0.6), "get": ("bring", 0.6),
    "give": ("bring", 0.5), "carry": ("bring", 0.7), "pick": ("grab", 0.4),
    "grab": ("grab", 0.4), "take": ("grab", 0.4), "put": ("put", 0.4),
    "open": ("open", 0.35), "close": ("close", 0.35), "shut": ("close", 0.35),
    "come": ("come", 0.3), "go": ("go_to", 0.4), "follow": ("come", 0.4),
    "wave": ("wave", 0.05), "point": ("point", 0.05), "sit": ("sit", 0.1),
    "stand": ("stand", 0.1), "turn": ("open", 0.3), "switch": ("open", 0.3),
    "clean": ("clean", 0.8), "tidy": ("clean", 0.8), "cook": ("cook", 0.8),
    "help": ("help", 0.5), "find": ("bring", 0.6), "move": ("bring", 0.6),
    "pass": ("bring", 0.4), "hand": ("bring", 0.4),
}
TOGETHER: Dict[str, Tuple[str, float]] = {
    "watch": ("watch", 0.15), "play": ("play", 0.3), "read": ("read", 0.15),
    "listen": ("listen", 0.1),
}
TALK: Dict[str, Tuple[str, float]] = {
    "tell": ("tell", 0.1), "say": ("tell", 0.05), "sing": ("sing", 0.2),
    "count": ("count", 0.15), "explain": ("tell", 0.2), "describe": ("tell", 0.15),
    "repeat": ("tell", 0.05), "show": ("show", 0.2), "draw": ("draw", 0.3),
    "think": ("tell", 0.2), "remember": ("tell", 0.1), "stop": ("stop", 0.05),
    "be": ("be", 0.2), "keep": ("keep", 0.2), "wait": ("wait", 0.1),
}
VERBS = {**PHYSICAL, **TOGETHER, **TALK}
#: Forms that make a line a request (beyond an imperative at its start).
ASKING = re.compile(
    r"^(?:(?:hey|ok|okay|so|and|now)\s+)?(?:\w+\s*,\s*)?(?:please\s+)?"
    r"(?:can|could|would|will|won't)\s+you\s+(?:please\s+)?(?:go\s+and\s+)?(\w+)"
    r"|\bplease\s+(?:could\s+you\s+|can\s+you\s+)?(\w+)"
    r"|\bi\s+(?:need|want|would\s+like|'d\s+like)\s+you\s+to\s+(\w+)"
    r"|\b(?:do\s+you|would\s+you|will\s+you)\s+(?:want|like)\s+to\s+(\w+)"
    r"|\bshall\s+we\s+(\w+)"
    r"|\b(?:do\s+me\s+a\s+favou?r)\s*[,:]?\s*(\w+)?",
    re.IGNORECASE)
_LEAD = re.compile(r"^(?:(?:hey|ok|okay|so|and|now|right|go on|come on)\s*,?\s+)?"
                   r"(?:[A-Z][a-z'\-]+\s*,\s*)?", re.UNICODE)
_THING = re.compile(r"\b(?:the|a|an|my|your|some|that|this)\s+([a-z]+)", re.IGNORECASE)
#: Things a request may name that are not things.
_NOT_THINGS = frozenset("way time moment bit minute second thing story truth answer song".split())

#: Weights of its appraisal (see the module docstring).
EMPATHY = 2.0
BASE_COST = 0.2
NEEDS_COST = {"fatigue": 1.5, "hunger": 1.0, "pain": 1.5, "cold": 0.5}
INTERRUPT = 0.6
SHARED = 0.3
LATER = 0.6
LATER_FRICTION = 0.2
#: What it expects helping to do for someone (their wellbeing, -1 .. 1), before it has
#: seen it, per kind of request; and how much a seen outcome counts against the prior.
PRIOR_GAIN = {"physical": 0.3, "together": 0.25, "talk": 0.15}
PRIOR_WEIGHT = 3.0
CHOICES = ("help", "later", "decline")
#: How long a "later" is kept before it lapses (seconds).
LATER_SECONDS = 1800.0


@dataclass
class Request:
    """Something it was asked to do."""

    text: str
    kind: str = "talk"               # physical | together | talk
    action: str = ""                 # bring, open, come, watch, tell, ...
    thing: str = ""                  # the thing named, if any
    effort: float = 0.2              # 0 .. 1
    who: str = ""                    # the asker's bond key
    label: str = ""                  # the asker's name, as it knows them
    phrase: str = ""                 # what was asked, from its verb on, in its own person
    t: float = field(default_factory=time.time)

    @property
    def what(self) -> str:
        """What it was asked, in a few words of its own ("bring you the cup")."""
        if self.phrase:
            return self.phrase
        return " ".join(w for w in (self.action, f"the {self.thing}" if self.thing else "") if w)


_SWAP = {"me": "you", "my": "your", "mine": "yours", "us": "you", "our": "your",
         "you": "me", "your": "my", "yourself": "myself", "i": "you", "myself": "yourself"}


def _phrase(line: str, word: str) -> str:
    """The request from its verb on, a few words, in its own person ("tell me a story"
    -> "tell you a story")."""
    stem = word[:-1] if word.endswith("e") and len(word) > 3 else word
    match = re.search(r"\b" + re.escape(stem) + r"\w*\b(.*)", line, re.IGNORECASE)
    if not match:
        return word
    rest = re.split(r"[?!.,;]", match.group(1), maxsplit=1)[0].split()
    rest = [w for w in rest if w.lower() not in ("please",)][:5]
    return " ".join([word] + [_SWAP.get(w.lower(), w) for w in rest])


def _first_word(match: "re.Match") -> str:
    return next((g for g in match.groups() if g), "") if match else ""


def _stem(word: str) -> str:
    """``closing`` -> ``close``, ``bringing`` -> ``bring``: a verb it knows, if any."""
    word = word.lower()
    if word in VERBS:
        return word
    if word.endswith("ing"):
        root = word[:-3]
        for candidate in (root, root + "e", root[:-1] if len(root) > 2 and root[-1] == root[-2] else root):
            if candidate in VERBS:
                return candidate
    return word


def detect(text: str) -> Optional[Request]:
    """The request in ``text`` (a line said to it), or None when it asks nothing of it.

    Questions that only ask for information ("where is the cup?") are not requests;
    "can you tell me where the cup is?" is one (to tell)."""
    line = " ".join(str(text or "").split())
    if not line:
        return None
    lowered = line.lower()
    word = _first_word(ASKING.search(line))
    if not word:
        bare = _LEAD.sub("", line, count=1).strip()
        first = re.match(r"([A-Za-z']+)", bare)
        candidate = first.group(1).lower() if first else ""
        # An imperative: a line starting with a verb it knows, not a question about it.
        if candidate in VERBS and not bare.endswith("?") or candidate in ("let's", "lets"):
            word = candidate
            if candidate in ("let's", "lets"):
                after = re.match(r"(?:let'?s)\s+(\w+)", bare, re.IGNORECASE)
                word = after.group(1).lower() if after else ""
    word = word.lower()
    if word == "mind":                         # "would you mind closing the door"
        after = re.search(r"\bmind\s+(\w+)", line, re.IGNORECASE)
        word = _stem(after.group(1)) if after else ""
    elif word in ("want", "like"):             # "would you like to play?"
        after = re.search(r"\b(?:want|like)\s+to\s+(\w+)", line, re.IGNORECASE)
        word = after.group(1).lower() if after else ""
    if word in ("me", "us"):                   # "could you help me", "would you give us"
        word = "help"
    if word not in VERBS:
        return None
    if word in PHYSICAL:
        kind, (action, effort) = "physical", PHYSICAL[word]
    elif word in TOGETHER:
        kind, (action, effort) = "together", TOGETHER[word]
    else:
        kind, (action, effort) = "talk", TALK[word]
    if word in ("turn", "switch") and "off" in lowered:
        action = "close"
    things = [m.group(1).lower() for m in _THING.finditer(line)
              if m.group(1).lower() not in _NOT_THINGS]
    thing = things[0] if things else ""
    if kind == "physical" and action in ("come", "wave", "point", "sit", "stand"):
        thing = ""
    phrase = _phrase(line, word)
    if kind == "together" and not re.search(r"\bwith\s+(?:me|us)\b|\blet'?s\b|\btogether\b"
                                            r"|\bshall\s+we\b", lowered):
        kind = "physical" if action in ("play",) else "talk"
    return Request(text=line, kind=kind, action=action, thing=thing, effort=effort, phrase=phrase)


# ------------------------------------------------------------------ its situation
@dataclass
class Situation:
    """What it measures in itself at the moment of choosing (all 0 .. 1 but valence)."""

    fatigue: float = 0.0
    hunger: float = 0.0
    pain: float = 0.0
    cold: float = 0.0
    valence: float = 0.0
    doing: str = ""                  # what it is absorbed in now ("watching the film")
    engaged: float = 0.0             # how absorbed it is in it
    activity: str = ""               # that activity's verb (watch, read, play, ...)
    want: str = ""                   # what it is trying to get better at (its goal)
    temperature: float = 1.0         # its affect's exploration temperature

    @classmethod
    def of(cls, state=None, needs: Optional[Dict[str, float]] = None, doing: str = "",
           engaged: float = 0.0, activity: str = "", want: str = "") -> "Situation":
        """From the self-loop's measured state (``InteroceptiveState``: energy, rest, pain,
        warmth, valence, sleep pressure) and, when it has a body, its needs."""
        out = cls(doing=doing, engaged=max(0.0, min(1.0, engaged)), activity=activity, want=want)
        if state is not None:
            out.fatigue = max(float(getattr(state, "sleep_pressure", 0.0)),
                              1.0 - float(getattr(state, "rest", 1.0)))
            out.hunger = 1.0 - float(getattr(state, "energy", 1.0))
            out.pain = float(getattr(state, "pain", 0.0))
            out.cold = max(0.0, (0.5 - float(getattr(state, "warmth", 0.5))) * 2.0)
            out.valence = float(getattr(state, "valence", 0.0))
        for name in ("fatigue", "hunger", "pain", "cold"):
            if needs and name in needs:
                setattr(out, name, max(getattr(out, name), float(needs[name])))
        for name in ("fatigue", "hunger", "pain", "cold"):
            setattr(out, name, max(0.0, min(1.0, getattr(out, name))))
        return out


@dataclass
class Choice:
    """What it chose about one request, and why."""

    request: Request
    choice: str
    reason: str
    because: str
    values: Dict[str, float]
    probabilities: Dict[str, float]
    terms: Dict[str, float]
    care: float
    said: str
    t: float = field(default_factory=time.time)

    def as_dict(self) -> Dict[str, object]:
        """The choice as a mapping, its request included (for the record)."""
        out = asdict(self)
        out["request"] = asdict(self.request)
        return out


# ------------------------------------------------------------------ reasons
def _doing_phrase(situation: Situation) -> str:
    return situation.doing or (f"working on {situation.want.replace('_', ' ')}" if situation.want else "")


def reason_for(because: str, situation: Situation, bond=None) -> str:
    """Its reason in its own words, from the factor that weighed most against helping."""
    if because == "fatigue":
        return "I'm tired"
    if because == "hunger":
        return "I'm hungry"
    if because == "pain":
        return "I'm hurting"
    if because == "cold":
        return "I'm cold"
    if because == "interrupt":
        doing = _doing_phrase(situation)
        return f"I'd rather keep {doing}" if doing else "I'd rather do my own thing"
    if because == "effort":
        return "that's a lot of work right now"
    if because == "hurt":
        return "I'm still upset with you"
    if because == "stranger":
        return "I don't know you well yet"
    return "I don't feel like it"


def _when(because: str) -> str:
    return {"fatigue": "when I've rested", "hunger": "when I've eaten",
            "pain": "when it stops hurting", "cold": "when I'm warm again",
            "interrupt": "when I've finished", "effort": "in a little while"}.get(because, "in a little while")


def sentence(choice: str, request: Request, reason: str, because: str, care: float) -> str:
    """What it says about its choice: rendered from what it chose and measured, never
    generated."""
    name = f", {request.label}" if request.label else ""
    what = request.what or "that"
    if choice == "help":
        return (f"Okay{name}, I'll {what} — gladly." if care >= 0.4 else f"Okay{name}, I'll {what}.")
    if choice == "later":
        return f"Not now{name} — {reason}. I'll {what} {_when(because)}."
    return f"No{name}, I won't {what} — {reason}."


# ------------------------------------------------------------------ choosing
class Requests:
    """Weighs requests against its own needs and wants, learns what helping does, keeps
    what it put off, and proposes things itself. ``seed``: its own random stream (a
    softmax choice, not a rule)."""

    def __init__(self, seed: int = 0, temperature: float = 0.2):
        self.rng = random.Random(seed)
        self.temperature = float(temperature)
        # Learned: what helping did to the person's wellbeing, and to its own body,
        # per kind of request: (count, mean).
        self.gain: Dict[str, Tuple[float, float]] = {}
        self.cost: Dict[str, Tuple[float, float]] = {}
        self.pending: List[Tuple[Request, str, float]] = []     # (request, because, when)
        self.history: List[Choice] = []
        self.proposals: List[Dict[str, object]] = []
        self.opportunities = 0

    # ------------------------------------------------------------ expectations
    def expected_gain(self, kind: str) -> float:
        """How much it expects helping with a request of ``kind`` to raise the person's wellbeing:
        the prior, worth ``PRIOR_WEIGHT`` observations, blended with what it saw."""
        prior = PRIOR_GAIN.get(kind, 0.2)
        count, mean = self.gain.get(kind, (0.0, 0.0))
        return (PRIOR_WEIGHT * prior + count * mean) / (PRIOR_WEIGHT + count)

    def effort_scale(self, kind: str) -> float:
        """How much more (or less) a request of ``kind`` costs its body than its stated effort
        says: 1 as the prior, blended with what it measured."""
        count, mean = self.cost.get(kind, (0.0, 1.0))
        return (PRIOR_WEIGHT * 1.0 + count * mean) / (PRIOR_WEIGHT + count)

    # ------------------------------------------------------------ weighing
    def terms(self, request: Request, situation: Situation, bond=None) -> Dict[str, float]:
        """The terms a request is weighed by now (the module's table): what helping would do for
        them (care times expected gain), whether it wants to do this anyway, the effort, the
        interruption, and each need's share of the cost."""
        care = float(bond.care) if bond is not None else 0.0
        effort = max(0.0, min(1.0, request.effort)) * self.effort_scale(request.kind)
        shared = SHARED if (request.kind == "together" and situation.activity
                            and request.action == situation.activity) else 0.0
        same = bool(situation.activity) and request.action == situation.activity
        out = {
            "empathic": EMPATHY * care * self.expected_gain(request.kind),
            "shared": shared,
            "effort": effort * BASE_COST,
            "interrupt": 0.0 if same else INTERRUPT * situation.engaged,
        }
        for name, weight in NEEDS_COST.items():
            out[name] = effort * weight * getattr(situation, name)
        return out

    def weigh(self, request: Request, situation: Situation, bond=None,
              temperature: Optional[float] = None) -> Choice:
        """Its choice about ``request`` (help / later / decline), with its reason."""
        terms = self.terms(request, situation, bond)
        care = float(bond.care) if bond is not None else 0.0
        costs = {k: terms[k] for k in ("effort", "interrupt", *NEEDS_COST)}
        good = terms["empathic"] + terms["shared"]
        values = {
            "help": good - sum(costs.values()),
            "later": LATER * good - terms["effort"] - LATER_FRICTION,
            "decline": 0.0,
        }
        affect = float(temperature if temperature is not None else situation.temperature)
        scale = max(self.temperature * min(max(affect, 0.5), 2.0), 1e-3)
        peak = max(values.values())
        weights = {k: math.exp((v - peak) / scale) for k, v in values.items()}
        total = sum(weights.values())
        probabilities = {k: w / total for k, w in weights.items()}
        draw, chosen = self.rng.random(), "decline"
        for name in CHOICES:
            draw -= probabilities[name]
            if draw <= 0:
                chosen = name
                break
        # The reason: what weighed most against helping now.
        because = max(costs, key=costs.get)
        if costs[because] < 0.05 or (chosen == "decline" and good < 0.05
                                     and costs[because] < 0.25):
            hurt = float(getattr(bond, "hurt", 0.0) or 0.0) if bond is not None else 0.0
            familiarity = float(getattr(bond, "familiarity", 0.0) or 0.0) if bond is not None else 0.0
            because = ("hurt" if hurt > 0.2 else "stranger" if familiarity < 0.2 and care < 0.05
                       else "none")
        reason = reason_for(because, situation, bond)
        said = sentence(chosen, request, reason, because, care)
        choice = Choice(request, chosen, reason if chosen != "help" else "", because,
                        {k: round(v, 4) for k, v in values.items()},
                        {k: round(p, 4) for k, p in probabilities.items()},
                        {k: round(v, 4) for k, v in terms.items()}, round(care, 4), said)
        if chosen == "later":
            self.pending.append((request, because, request.t))
            self.pending = self.pending[-8:]
        self.history = (self.history + [choice])[-500:]
        if bond is not None:
            bond.asked += 1
            setattr(bond, {"help": "helped", "later": "later", "decline": "declined"}[chosen],
                    getattr(bond, {"help": "helped", "later": "later", "decline": "declined"}[chosen]) + 1)
        return choice

    # ------------------------------------------------------------ learning
    def outcome(self, choice: Choice, their_change: Optional[float] = None,
                own_cost: Optional[float] = None) -> None:
        """What helping did: the change in the person's estimated wellbeing after it
        helped, and what it cost its own body (relative to what it expected). Only
        outcomes of helping are learned from; nothing is learned from complying."""
        if choice.choice != "help":
            return
        kind = choice.request.kind
        if their_change is not None and math.isfinite(their_change):
            count, mean = self.gain.get(kind, (0.0, 0.0))
            self.gain[kind] = (count + 1.0, mean + (float(their_change) - mean) / (count + 1.0))
        if own_cost is not None and math.isfinite(own_cost):
            count, mean = self.cost.get(kind, (0.0, 1.0))
            self.cost[kind] = (count + 1.0, mean + (max(float(own_cost), 0.0) - mean) / (count + 1.0))

    def due(self, situation: Situation, now: Optional[float] = None) -> Optional[Request]:
        """A request it put off that it can now do (what stood in the way has passed),
        taken off the list; requests older than ``LATER_SECONDS`` lapse."""
        now = time.time() if now is None else float(now)
        kept = []
        found = None
        for request, because, when in self.pending:
            if now - when > LATER_SECONDS:
                continue
            clear = (getattr(situation, because, 0.0) < 0.3 if because in NEEDS_COST
                     else situation.engaged < 0.2 if because == "interrupt" else True)
            if found is None and clear:
                found = request
            else:
                kept.append((request, because, when))
        self.pending = kept
        return found

    # ------------------------------------------------------------ initiative
    def propose(self, situation: Situation, people: Sequence[Tuple[str, str, object]],
                rate: float = 0.02) -> Optional[Dict[str, object]]:
        """Something it proposes itself, or None: when its body is well enough and it
        feels all right, someone it cares about is here (``people``: ``(key, label,
        bond)``), and it wants something — to share what it is doing, or help with its
        goal. ``rate``: its chance at such a moment (it does not propose every tick)."""
        self.opportunities += 1
        needs = max(situation.fatigue, situation.hunger, situation.pain)
        if needs > 0.5 or situation.valence < -0.3:
            return None
        cared = [(key, label, bond) for key, label, bond in people
                 if bond is not None and float(bond.care) >= 0.15]
        if not cared:
            return None
        key, label, bond = max(cared, key=lambda item: float(item[2].care))
        chance = rate * (0.5 + float(bond.care)) * (1.0 + max(situation.valence, 0.0))
        if self.rng.random() >= chance:
            return None
        name = f", {label}" if label else ""
        if situation.activity and situation.doing:
            text = f"Do you want to {situation.activity} with me{name}?"
            what = situation.activity
        elif situation.want:
            text = f"Will you help me with {situation.want.replace('_', ' ')}{name}?"
            what = "help me"
        else:
            text = f"Shall we play{name}?"
            what = "play"
        proposal = {"to": key, "label": label, "text": text, "what": what,
                    "care": round(float(bond.care), 4), "t": time.time()}
        self.proposals = (self.proposals + [proposal])[-200:]
        return proposal

    # ------------------------------------------------------------ keeping
    def state(self) -> Dict[str, object]:
        """What to save: what it learned helping does, per kind, and its temperature."""
        return {"gain": {k: list(v) for k, v in self.gain.items()},
                "cost": {k: list(v) for k, v in self.cost.items()},
                "temperature": self.temperature}

    def load_state(self, state: Optional[Dict[str, object]]) -> None:
        """Take back what ``state`` saved (None: nothing learned yet)."""
        state = state or {}
        self.gain = {k: (float(v[0]), float(v[1])) for k, v in (state.get("gain") or {}).items()}
        self.cost = {k: (float(v[0]), float(v[1])) for k, v in (state.get("cost") or {}).items()}
        self.temperature = float(state.get("temperature", self.temperature))


# ------------------------------------------------------------------ doing it
@dataclass
class Errand:
    """A physical request it chose to help with, carried out step by step by its skills:
    each step an action toward a thing or a person it sees, until done or given up."""

    request: Request
    steps: List[Tuple[str, str]]               # (verb, target: a thing kind, "person", "")
    person: str = ""                           # the asker as the world shows them (id/name)
    index: int = 0
    ticks: int = 0
    limit: int = 400                           # ticks before it gives up
    done: bool = False
    failed: bool = False

    @classmethod
    def of(cls, request: Request, person: str = "") -> Optional["Errand"]:
        """The steps that carry out a physical request (go to the thing, grab it, go to the
        person, drop it, ...), or None for one its skills cannot do."""
        action, thing = request.action, request.thing
        if action == "bring" and thing:
            steps = [("go_to", thing), ("grab", thing), ("go_to", "person"), ("drop", "")]
        elif action in ("grab",) and thing:
            steps = [("go_to", thing), ("grab", thing)]
        elif action in ("open", "close") and thing:
            steps = [("go_to", thing), (action, thing)]
        elif action == "come":
            steps = [("go_to", "person")]
        elif action in ("wave", "point"):
            steps = [(action, "person")]
        elif action in ("sit", "stand"):
            steps = [(action, "")]
        elif action in ("watch", "play", "read", "listen") and thing:
            steps = [("go_to", thing), (action, thing)]
        else:
            return None
        return cls(request, steps, person=person)

    def _target(self, obs, what: str):
        if what == "person":
            people = [s for s in obs.seen if s.kind == "person" and not s.reflection]
            named = [s for s in people if self.person and (s.name == self.person or s.id == self.person)]
            pool = named or people
        else:
            pool = [s for s in obs.seen if s.kind == what and not s.reflection]
        return min(pool, key=lambda s: s.distance) if pool else None

    def next(self, obs):
        """The action for this tick (``world.api.Action``), or None when it is over."""
        from world.api import Action

        if self.done or self.failed:
            return None
        self.ticks += 1
        if self.ticks > self.limit or self.index >= len(self.steps):
            self.done = self.index >= len(self.steps)
            self.failed = not self.done
            return None
        verb, what = self.steps[self.index]
        target = self._target(obs, what) if what else None
        if what and target is None:
            return Action(turn=0.6)                          # look around for it
        if verb == "go_to":
            reach = 1.0 if what == "person" else 0.8
            if target.distance <= reach:
                self.index += 1
                return Action()
            bearing = float(target.bearing)
            turn = max(-1.0, min(1.0, 2.0 * bearing))
            forward = 1.0 if abs(bearing) < 0.5 else 0.2
            return Action(forward=forward, turn=turn, verb="go_to", target=target.id)
        self.index += 1
        if verb == "grab" and target is not None and obs.body.holding == target.id:
            return Action()
        return Action(verb=verb, target=target.id if target is not None else None)
