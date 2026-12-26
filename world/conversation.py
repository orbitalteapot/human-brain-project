"""How the people of the house take turns talking with the being, and when they stop.

The soak (``docs/soak.md``, finding A) found the household answering every line the being
said, all day, with nothing to end it: 547 answers in ten minutes of world time to a being
that answered every line it heard. A person here talks like a person instead. Each person
has one ``Conversations``, and it decides, for each line said to them, whether they take a
turn. Whatever then speaks the turn (the template, the person's own model through
``world/minds.py`` or ``world/people_minds.py``, or a model hosting them through the
person-runner) speaks only the turns given here:

* **One answer a turn.** Lines said to them while their answer is still to come (on their
  lips, or their model still thinking) are part of the same turn: heard, not answered
  again. A turn is open for at most ``TURN_SECONDS`` if the answer never comes.
* **Not every line.** A question, a greeting, goodbye, thanks, their own name, a gesture
  or a touch is answered while the conversation lasts; any other remark after the first
  is answered about ``REMARK_CHANCE`` of the time (they listen to the rest).
* **Conversations end.** After ``ANSWERS`` answers (drawn per conversation) they close it
  with a line of their own ("Anyway, I'd better get on.") and go back to what they were
  doing. For ``REST_SECONDS`` after (drawn), they start nothing with that body again and
  answer only a question that names them, or a touch. A conversation nobody speaks in
  for ``LAPSE_SECONDS`` is over by itself (no closing line, no rest).
* **A bound.** At most ``PER_MINUTE`` lines a minute of world time in answer to anyone
  (closing lines and gestures answered included). A hosted model's own unasked lines
  count too, and are refused past it.

Everything is in world time and on each person's own random stream, so a world with a
seed plays the same conversations every time. ``World.ask`` (the measures' and the
scenarios' questions) is not a conversation and is not paced.
"""

from __future__ import annotations

import random
import re
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Optional, Tuple

from .api import TICK_SECONDS

#: How many answers a conversation has before they close it (inclusive range, drawn).
ANSWERS: Tuple[int, int] = (4, 6)
#: How long after closing a conversation they start nothing with that body (seconds, drawn).
REST_SECONDS: Tuple[float, float] = (120.0, 300.0)
#: A conversation in which nobody has spoken for this long is over (seconds).
LAPSE_SECONDS = 20.0
#: The longest a turn stays open waiting for its answer to be said (seconds).
TURN_SECONDS = 15.0
#: The most lines a person says in answer to anyone in one minute of world time.
PER_MINUTE = 6
#: How often a plain remark (no question, greeting or name) after the first is answered.
REMARK_CHANCE = 0.6
#: What they say to close a conversation.
CLOSINGS = ("Anyway, I'd better get on.", "Right, I'll get on now.", "Let's talk again later.",
            "Well, back to what I was doing.")

_QUESTION_START = re.compile(
    r"^\s*(?:\w+\s*,\s*)?(?:what|where|who|whose|when|why|how|which|is|are|am|do|does|did|can|could|will|"
    r"would|shall|should)\b", re.IGNORECASE)
_SOCIAL = re.compile(r"\b(?:hello|hi|hey|hiya|good (?:morning|afternoon|evening|night)|bye|goodbye|goodnight|"
                     r"thank|thanks|sorry|please)\b", re.IGNORECASE)


def asks(text: str) -> bool:
    """Whether a line is a question."""
    text = str(text or "").strip()
    return text.endswith("?") or bool(_QUESTION_START.match(text))


def wants_answer(text: str) -> bool:
    """A line people answer whenever they are talking at all: a question, a greeting,
    goodbye, thanks, sorry, please."""
    return asks(text) or bool(_SOCIAL.search(str(text or "")))


@dataclass
class Conversation:
    """One conversation with one body (``partner``): the tick it began, the tick of its last
    line, the answers given in it so far and how many it has before it is closed."""

    partner: str
    started: int
    last: int                     # the tick of the last line in it, from either side
    answers: int
    limit: int


class Conversations:
    """One person's conversations, and the turns they take in them (see the module)."""

    def __init__(self, seed: int):
        self.rng = random.Random(seed)
        self.open: Dict[str, Conversation] = {}
        self.resting: Dict[str, int] = {}             # partner -> the tick their rest ends
        self.pending: Dict[str, int] = {}             # partner -> the tick a turn's answer is due by
        self.spoken: Deque[int] = deque()             # ticks of their answers in the last minute
        self.counts = {"answered": 0, "closed": 0, "same_turn": 0, "listened": 0, "resting": 0,
                       "over_minute": 0, "lapsed": 0}

    # ---------------------------------------------------------------- the clock --
    def _tidy(self, tick: int) -> None:
        minute = int(round(60.0 / TICK_SECONDS))
        while self.spoken and tick - self.spoken[0] >= minute:
            self.spoken.popleft()
        lapse = int(round(LAPSE_SECONDS / TICK_SECONDS))
        for partner in [p for p, c in self.open.items() if tick - c.last > lapse]:
            del self.open[partner]
            self.counts["lapsed"] += 1
        for partner in [p for p, due in self.pending.items() if tick > due]:
            del self.pending[partner]
        for partner in [p for p, until in self.resting.items() if tick >= until]:
            del self.resting[partner]

    def budget_left(self, tick: int) -> int:
        """How many more answers they may give in this minute of world time."""
        self._tidy(tick)
        return max(PER_MINUTE - len(self.spoken), 0)

    # ------------------------------------------------------------------ turns --
    def turn(self, tick: int, partner: str, text: str = "", named: bool = False, kind: str = "line",
             grace_seconds: float = TURN_SECONDS) -> Optional[str]:
        """Someone (``partner``, a body's id) said ``text`` to them, or made a gesture at
        them (``kind`` "gesture") or touched them ("touch"). Returns "answer" (take the
        turn: answer it), "close" (take the turn: close the conversation) or None (heard,
        not answered). ``named``: the line says their name. ``grace_seconds``: how long the
        answer may take to come (a hosted person's model has its grace)."""
        self._tidy(tick)
        conversation = self.open.get(partner)
        if conversation is not None:
            conversation.last = tick
        if partner in self.pending:
            self.counts["same_turn"] += 1
            return None                                # their answer is still to come
        resting = partner in self.resting
        urgent = kind == "touch" or (named and asks(text))
        if resting and not urgent:
            self.counts["resting"] += 1
            return None
        if len(self.spoken) >= PER_MINUTE:
            self.counts["over_minute"] += 1
            return None
        if resting:                                    # answered, but no new conversation begins
            return self._take(tick, partner, "answer", grace_seconds)
        if conversation is None:
            conversation = Conversation(partner, tick, tick, 0, self.rng.randint(*ANSWERS))
            self.open[partner] = conversation
        if conversation.answers >= conversation.limit:
            self.close(tick, partner)
            return self._take(tick, partner, "close", grace_seconds)
        must = kind in ("gesture", "touch") or named or wants_answer(text)
        if not must and conversation.answers > 0 and self.rng.random() >= REMARK_CHANCE:
            self.counts["listened"] += 1
            return None
        conversation.answers += 1
        return self._take(tick, partner, "answer", grace_seconds)

    def _take(self, tick: int, partner: str, what: str, grace_seconds: float) -> str:
        self.spoken.append(tick)
        self.pending[partner] = tick + max(1, int(round(grace_seconds / TICK_SECONDS)))
        self.counts["answered" if what == "answer" else "closed"] += 1
        return what

    def said(self, partner: str) -> None:
        """Their answer to ``partner`` was said: the turn is over."""
        self.pending.pop(partner, None)

    def opened(self, tick: int, partner: str) -> None:
        """They began a conversation themselves (a greeting): it counts as an answer."""
        self._tidy(tick)
        conversation = self.open.get(partner)
        if conversation is None:
            conversation = Conversation(partner, tick, tick, 0, self.rng.randint(*ANSWERS))
            self.open[partner] = conversation
        conversation.last = tick
        conversation.answers += 1

    def close(self, tick: int, partner: str) -> None:
        """The conversation with ``partner`` is over; they rest from it for a while."""
        self.open.pop(partner, None)
        low, high = REST_SECONDS
        self.resting[partner] = tick + int(round(self.rng.uniform(low, high) / TICK_SECONDS))

    def closing(self) -> str:
        """A closing line, drawn from ``CLOSINGS`` on their own random stream."""
        return self.rng.choice(CLOSINGS)

    def talking_with(self, tick: int, partner: str) -> bool:
        """Whether a conversation with ``partner`` is going on now."""
        self._tidy(tick)
        return partner in self.open

    # ------------------------------------------------------- their own lines --
    def may_say(self, tick: int) -> bool:
        """Whether a line of their own (a hosted model's unasked words) fits this minute."""
        return self.budget_left(tick) > 0

    def spoke(self, tick: int) -> None:
        """They said a line of their own (a hosted model's unasked words): it counts against
        this minute's bound."""
        self._tidy(tick)
        self.spoken.append(tick)

    def state(self, tick: int) -> Dict[str, object]:
        """What the conversations are now (for the runner, a page, a test)."""
        self._tidy(tick)
        return {"open": {p: {"answers": c.answers, "limit": c.limit, "since": c.started}
                         for p, c in self.open.items()},
                "resting": dict(self.resting), "pending": sorted(self.pending),
                "this_minute": len(self.spoken), "counts": dict(self.counts)}
