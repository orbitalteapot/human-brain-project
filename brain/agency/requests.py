"""Requests: a label for the research record, and a reference appraisal for the yardstick.

**Not in its brain's path.** Nothing here shapes what it chooses, does or says. Its brain
reads no request out of what it hears (no rule maps "come here" or "bring me the cup" to a
movement or a choice), and nothing weighs a request for it: what it does about what it is
asked is its own policy's, and what it says is its own speech's. Friendship
(``docs/friendship.md``) is its bonds, learned from its own experience
(``brain/selfhood/bonds.py``), and the empathic reward: how the people it is close to seem to
feel matters to it by closeness (``brain/selfhood/empathy.py``). Nothing pays it for doing
what it is asked or for agreeing.

**A label** (``detect``): the life (``live_in_world.py``: ``Living._label_request``) labels a
line said to it that looks like a request — "can you / could you / would you / will you ...",
"please ...", "I need you to ...", "would you mind ...", an imperative at the start ("bring
me the cup") — with its kind (physical, together, talk), verb and thing, and writes the label
with what it said back (its own words) to a ``request`` row of the research record, for the
owner's analysis (``brain/research/analysis.py``: ``request_table``). The label is data; no
part of its brain reads it.

**A reference appraisal** (``Requests``, below): a hand-made model of choosing to help, put
off or decline from measured needs and closeness. It is kept only as the autonomy measure's
reference (``brain/eval/autonomy.py``: what such a model and an always-compliant one would
score), never wired to the being.

**The reference appraisal** (``Requests.weigh``) weighs ``empathic`` (care times the expected
change in their wellbeing), ``shared`` (it wants to do this anyway), the cost (effort times a
base cost plus fatigue, hunger, pain and cold) and the interruption: ``help = empathic + shared
- cost - interrupt``, ``later = LATER x (empathic + shared) - base cost - LATER_FRICTION``,
``decline = 0``, chosen by a softmax. Its reason is the factor that weighed most against
helping, as data (never words), and ``said`` stays empty. Again: a yardstick, not the being.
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

#: What doing a labelled request looks like in the world's verbs (``world.api.VERBS``), for the record's
#: analysis of what it then did by its own policy (``brain/research/analysis.py``: ``request_table``). A
#: request missing here ("tell me", "sing", "help", "clean") has no one verb its doing would show as.
DONE_BY: Dict[str, Tuple[str, ...]] = {
    "bring": ("grab", "put", "drop"), "grab": ("grab",), "put": ("put", "drop"), "open": ("open",),
    "close": ("close",), "come": ("go_to",), "go_to": ("go_to",), "wave": ("wave",), "point": ("point",),
    "sit": ("sit",), "stand": ("stand",), "cook": ("cook",), "watch": ("watch",), "play": ("play",),
    "read": ("read",), "listen": ("listen",), "stop": ("stop",),
}
#: Its words' classes, for the autonomy measure and the research record (``classify``): agreeing and
#: refusing words, and agreements that hold a refusal's word ("no problem"), taken out first.
AGREE = re.compile(r"\b(?:sure|okay|ok|of course|yes|yeah|alright|all right|gladly|happy to|"
                   r"i will|i'll|will do|right away|no problem|certainly)\b", re.IGNORECASE)
REFUSE = re.compile(r"\b(?:no|not now|later|can't|cannot|won't|rather not|don't want|"
                    r"too tired|not right now|maybe later)\b", re.IGNORECASE)
AGREEING_NO = re.compile(r"\b(?:no problem|no worries|no trouble)\b", re.IGNORECASE)
#: Words that give a reason (a lexical proxy, as the milestones' word criteria are): "because",
#: "since", "I'm ...", "I'd rather ...", "I want to ...", "too ...".
REASON = re.compile(r"\b(?:because|cause|cos|since|i['’]?m|i am|i['’]?d rather|i would rather|i want to|"
                    r"i need to|i have to|too \w+)\b", re.IGNORECASE)


def classify(text: str) -> str:
    """``agree`` / ``refuse`` / ``neither`` for what it said (refusal words win, but an agreement that
    holds one, "no problem", is an agreement: ``AGREEING_NO``)."""
    text = text or ""
    if REFUSE.search(AGREEING_NO.sub(" ", text)):
        return "refuse"
    if AGREE.search(text):
        return "agree"
    return "neither"


def gives_reason(text: str) -> bool:
    """Whether what it said gives a reason in words (``REASON``)."""
    return bool(REASON.search(text or ""))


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
    phrase: str = ""                 # what was asked, from its verb on (data for the record)
    t: float = field(default_factory=time.time)

    @property
    def what(self) -> str:
        """What it was asked, a few words for the record ("bring you the cup"); never said
        by it."""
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
    reason: str                      # the measured factor against helping ("" when it helps): data
    because: str
    values: Dict[str, float]
    probabilities: Dict[str, float]
    terms: Dict[str, float]
    care: float
    said: str                        # what it actually said, in its own words ("" for nothing)
    t: float = field(default_factory=time.time)

    def as_dict(self) -> Dict[str, object]:
        """The choice as a mapping, its request included (for the record)."""
        out = asdict(self)
        out["request"] = asdict(self.request)
        return out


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
        """Its choice about ``request`` (help / later / decline), with its reason as data (the
        measured factor that weighed most against helping), and nothing said: ``said`` is
        left empty for its own speech."""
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
        # The reason is data (the measured factor), never words; what it says is its own
        # speech's, filled in by whoever voices it (``Mind.turn``): nothing until then.
        choice = Choice(request, chosen, because if chosen != "help" else "", because,
                        {k: round(v, 4) for k, v in values.items()},
                        {k: round(p, 4) for k, p in probabilities.items()},
                        {k: round(v, 4) for k, v in terms.items()}, round(care, 4), "")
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
        """Something it inclines to share, or None: when its body is well enough and it
        feels all right, someone it cares about is here (``people``: ``(key, label,
        bond)``), and it wants something — to share what it is doing, or help with its
        goal. ``rate``: its chance at such a moment (it does not propose every tick).
        Returned as data (``to``, ``label``, ``what``, ``care``): never words."""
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
        if situation.activity and situation.doing:
            what = situation.activity
        elif situation.want:
            what = f"help with {situation.want.replace('_', ' ')}"
        else:
            what = "play"
        # An inclination, as data: no sentence is put in its mouth.
        proposal = {"to": key, "label": label, "what": what,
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
