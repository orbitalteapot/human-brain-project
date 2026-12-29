"""What inherited speech speaks from: the moment, in words.

A brain that inherits its language (``brain/regions/donor.py``) can already put sentences
together, but the way in from its own state is untrained at birth. Speaking from that state
alone it says words that have nothing to do with anything. So its speech is also given the
moment as text, in the being's own terms: where its body is and how it feels, what it sees,
and what was just said to it. Only what it perceives is written there. Its state still
enters, quietly at first (``donor.PREFIX_GAIN``), and counts for more as training makes it
mean something.

A brain whose speech was grown from nothing (bytes) speaks from its state alone, as before.

**Not its name, and no words in its mouth.** The frame calls it by a neutral label
(``NAMELESS``), never by the name people gave it: its name is the household's and the
world's to use when they speak to it, and it learns it by being called it (what was said to
it is in the frame, word for word). Nothing in the frame says "its name is ..." or "I am
...", and no example exchange is put in its mouth: the only lines of its own there are ones
it said.
"""

from __future__ import annotations

import time
from collections import deque
from contextlib import contextmanager
from typing import Callable, Iterable, List, Optional, Tuple

#: How long an exchange stays part of the talk (seconds), and how many of them.
RECENT, TURNS = 180.0, 3
#: The neutral label its lines carry in the frame: never the name it was given.
NAMELESS = "Child"


def _list(words: List[str]) -> str:
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def situation(obs, most: int = 6) -> str:
    """What it perceives now, in a few plain sentences, under the neutral label ``NAMELESS``
    (never the name it was given)."""
    name = NAMELESS
    body = obs.body
    seen: List[str] = []
    for thing in sorted((s for s in obs.seen if not s.reflection), key=lambda s: s.distance):
        word = thing.name or ("someone" if thing.kind in ("person", "being", "visitor")
                              else ("an " if thing.kind[:1] in "aeiou" else "a ") + thing.kind.replace("_", " "))
        if word not in seen:
            seen.append(word)
    felt = [word for word, true in (("hurt", body.pain > 0.3), ("hungry", body.energy < 0.4),
                                    ("tired", body.rest < 0.3), ("cold", body.warmth < 0.35)) if true]
    said = [f"{name} is a small child who is still learning about the world. {name} is at home, {body.posture}.",
            f"{name} sees {_list(seen[:most])}." if seen else f"{name} sees nothing in particular.",
            f"{name} feels {_list(felt) if felt else 'well'}."]
    return " ".join(said)


def _line(text: str, most: int = 300) -> str:
    return " ".join(str(text).split())[:most]


def frame(where: Optional[str], heard: str = "", speaker: str = "",
          before: Iterable[Tuple[str, str, str]] = (), thought: str = "", thinking: bool = False) -> str:
    """The text its words continue: the moment, the talk so far, what was said, its turn.

    Its lines carry the neutral label ``NAMELESS``, never its given name, and the only lines of its
    own in the frame are ones it said (``before``): no example exchange is put in its mouth.
    ``thought``: what it thought this turn (``thinking.py``), a line of its own before its turn, so
    that what it says continues from the talk and from its own thought. ``thinking``: the text a
    thought continues instead, the same talk ending in the opening of that line."""
    name = NAMELESS
    where = where or f"{name} is a small child who is still learning about the world."
    if not heard.strip():                     # nobody spoke: it says what it notices
        if thinking:
            return f"{where}\n({name} thinks:"
        mind = f" ({name} thinks: {_line(thought)})" if thought.strip() else ""
        return f"{where}{mind} {name} says one short thing about what {name} sees or feels now.\n{name}:"
    lines = [where, f"{name} listens and answers in short, simple English sentences.", ""]
    for who, what, answer in before:
        lines += [f"{who}: {_line(what)}", f"{name}: {_line(answer)}"]
    who = speaker if speaker and speaker not in ("you", "someone") else "Visitor"
    lines.append(f"{who}: {_line(heard)}")
    if thinking:
        return "\n".join(lines) + f"\n({name} thinks:"
    if thought.strip():
        lines.append(f"({name} thinks: {_line(thought)})")
    return "\n".join(lines) + f"\n{name}:"


def _recent(session) -> list:
    """The exchanges still part of the talk: ``(who, heard, said)``, oldest first."""
    recent = session.__dict__.setdefault("_talk", deque(maxlen=TURNS))
    now = time.monotonic()
    return [t[1:] for t in recent if now - t[0] < RECENT]


def thinking(session, heard: str, speaker: str = "") -> str:
    """The text a thought of inherited speech continues: the moment, the talk so far and what was
    said, then the opening of a line of its own thought (``frame(thinking=True)``)."""
    return frame(session.__dict__.get("situation"), heard, speaker, _recent(session), thinking=True)


@contextmanager
def opened(speech, tokenizer, text: str):
    """While inside, ``speech`` continues ``text`` when it speaks (only inherited speech does)."""
    if not getattr(speech, "converses", False):
        yield False
        return
    from .thinking import _ids

    speech.__dict__["_opening"] = _ids(tokenizer, text)
    try:
        yield True
    finally:
        speech.__dict__["_opening"] = None


class Pace:
    """When it speaks without being spoken to. A young motor cortex chooses to speak at almost any
    moment, and talking all the time nobody can answer it, nor can it listen. So a remark of its own
    waits ``GAP`` seconds after its last words and ``LISTEN`` seconds after anyone else's, and one it
    made lately is not made again. Answers are never held back."""

    GAP, LISTEN, LATELY = 20.0, 8.0, 12

    def __init__(self, tick_seconds: float = 0.2):
        self.gap, self.listen = int(self.GAP / tick_seconds), int(self.LISTEN / tick_seconds)
        self.spoke: Optional[int] = None
        self.others: Optional[int] = None
        self.lines: deque = deque(maxlen=self.LATELY)

    def may(self, obs) -> bool:
        """Whether a remark of its own fits this moment (and notes whoever is speaking)."""
        tick = int(obs.tick)
        if any(h.text and not h.own for h in obs.heard):
            self.others = tick
        return all(at is None or tick < at or tick - at >= wait
                   for at, wait in ((self.spoke, self.gap), (self.others, self.listen)))

    def remark(self, line: Optional[str], tick: int) -> Optional[str]:
        """``line``, or None when it said the same lately."""
        plain = " ".join((line or "").lower().split())
        if not plain or plain in self.lines:
            return None
        self.said(line, tick)
        return line

    def said(self, line: str, tick: int) -> None:
        """Note words it said aloud."""
        self.spoke = int(tick)
        self.lines.append(" ".join(line.lower().split()))


def answer(session, speech, heard: str, speaker: str, speak: Callable[[bool], str],
           thought: str = "") -> str:
    """What it says to ``heard``: ``speak(talking)`` run with the moment and the recent talk as its
    opening, and its own ``thought`` of this turn before its line when it had one. An answer it gave
    to something else just before is no answer: it is asked again without the talk so far, which is
    what it was copying. The exchange is kept as part of the talk."""
    def once(talking: bool):
        yield from ()                          # a generator of no steps: ``speak`` all at once
        return speak(talking)

    from .thinking import drive

    return drive(answer_steps(session, speech, heard, speaker, once, thought=thought))


def answer_steps(session, speech, heard: str, speaker: str, speak, thought: str = ""):
    """``answer`` with ``speak(talking)`` a generator of steps (``generate_steps``): yields as it
    does, returns the words."""
    if not getattr(speech, "converses", False):
        return (yield from speak(False))
    who = speaker if speaker and speaker not in ("you", "someone") else "Visitor"
    recent = session.__dict__.setdefault("_talk", deque(maxlen=TURNS))
    now = time.monotonic()
    before = _recent(session)
    where = session.__dict__.get("situation")
    with opened(speech, session.tokenizer, frame(where, heard, speaker, before, thought=thought)):
        said = yield from speak(True)
    if said.strip().lower() in {b[2].strip().lower() for b in before}:
        recent.clear()
        with opened(speech, session.tokenizer, frame(where, heard, speaker, thought=thought)):
            said = yield from speak(True)
    if heard.strip() and said.strip():
        recent.append((now, who, heard, said))
    return said
