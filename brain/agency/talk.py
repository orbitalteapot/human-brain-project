"""What inherited speech speaks from: the moment, in words.

A brain that inherits its language (``brain/regions/donor.py``) can already put sentences
together, but the way in from its own state is untrained at birth. Speaking from that state
alone it says words that have nothing to do with anything. So its speech is also given the
moment as text, in the being's own terms: where its body is and how it feels, what it sees,
and what was just said to it. Only what it perceives is written there. Its state still
enters, quietly at first (``donor.PREFIX_GAIN``), and counts for more as training makes it
mean something.

A brain whose speech was grown from nothing (bytes) speaks from its state alone, as before.
"""

from __future__ import annotations

import time
from collections import deque
from contextlib import contextmanager
from typing import Callable, Iterable, List, Optional, Tuple

#: How long an exchange stays part of the talk (seconds), and how many of them.
RECENT, TURNS = 180.0, 3
NAMELESS = "Child"


def _list(words: List[str]) -> str:
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def situation(obs, name: Optional[str] = None, most: int = 6) -> str:
    """What it perceives now, in a few plain sentences."""
    name = name or NAMELESS
    body = obs.body
    seen: List[str] = []
    for thing in sorted((s for s in obs.seen if not s.reflection), key=lambda s: s.distance):
        word = thing.name or ("someone" if thing.kind in ("person", "being", "visitor")
                              else ("an " if thing.kind[:1] in "aeiou" else "a ") + thing.kind.replace("_", " "))
        if word not in seen:
            seen.append(word)
    felt = [word for word, true in (("hurt", body.pain > 0.3), ("hungry", body.energy < 0.4),
                                    ("tired", body.rest < 0.3), ("cold", body.warmth < 0.35)) if true]
    said = [f"{name} is a young child at home, {body.posture}.",
            f"{name} sees {_list(seen[:most])}." if seen else f"{name} sees nothing in particular.",
            f"{name} feels {_list(felt) if felt else 'well'}."]
    return " ".join(said)


def _line(text: str, most: int = 300) -> str:
    return " ".join(str(text).split())[:most]


def frame(where: Optional[str], name: Optional[str] = None, heard: str = "", speaker: str = "",
          before: Iterable[Tuple[str, str, str]] = ()) -> str:
    """The text its words continue: the moment, the talk so far, what was said, its turn."""
    name = name or NAMELESS
    lines = [where or f"{name} is a young child at home.",
             f"{name} answers in short, simple English sentences.", "",
             "Visitor: Good morning!", f"{name}: Good morning! It is nice to see you."]
    for who, what, answer in before:
        lines += [f"{who}: {_line(what)}", f"{name}: {_line(answer)}"]
    if heard.strip():
        who = speaker if speaker and speaker not in ("you", "someone") else "Visitor"
        lines.append(f"{who}: {_line(heard)}")
    return "\n".join(lines) + f"\n{name}:"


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


def answer(session, speech, heard: str, speaker: str, speak: Callable[[bool], str]) -> str:
    """What it says to ``heard``: ``speak(talking)`` run with the moment and the recent talk as its
    opening. An answer it gave to something else just before is no answer: it is asked again without
    the talk so far, which is what it was copying. The exchange is kept as part of the talk."""
    if not getattr(speech, "converses", False):
        return speak(False)
    who = speaker if speaker and speaker not in ("you", "someone") else "Visitor"
    recent = session.__dict__.setdefault("_talk", deque(maxlen=TURNS))
    now = time.monotonic()
    before = [t[1:] for t in recent if now - t[0] < RECENT]
    where, name = session.__dict__.get("situation"), session.__dict__.get("called")
    with opened(speech, session.tokenizer, frame(where, name, heard, speaker, before)):
        said = speak(True)
    if said.strip().lower() in {b[2].strip().lower() for b in before}:
        recent.clear()
        with opened(speech, session.tokenizer, frame(where, name, heard, speaker)):
            said = speak(True)
    if heard.strip() and said.strip():
        recent.append((now, who, heard, said))
    return said
