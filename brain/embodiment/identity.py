"""Its name: none until it is given one, and then its own.

Nothing in the code names the being. ``--name`` gives it a name when it is started; a
being started without one **has no name yet** — it lives in the world under a handle
(``newborn``) that no one there calls it by, and the people of the house greet it
without a name. Its owner names it in the world, by saying so where it can hear:

    "your name is Nova"  ·  "you are called Nova"  ·  "I'll call you Nova"  ·  "I name you Nova"

Only the owner can (the voice the world says is the owner's: ``--owner``, the visitor's
name). Anyone else saying it is heard like anything else and changes nothing. Once
named it keeps the name:

* **here** — ``<checkpoint>.identity.json`` (its name, who gave it, when; read at every
  start, so a restart, a night or a move to another world keeps it);
* **in its autobiography** — a ``name`` episode (``SelfModel.remember_self``), so its
  self knows when and from whom it got its name;
* **in what it was told** — the naming goes into the journal the night consolidates
  ("What is your name? / My name is Nova."), so the night puts it into the weights;
* **in the world** — the world is told (``rename``): everyone there calls it by it from
  then on, and it joins as that.

The owner can give it another name later in the same way; the last name given is the
one it has, and every naming stays in its autobiography.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional

#: The handle a being with no name lives under in a world (no one calls it this).
HANDLE = "newborn"

_PHRASES = [
    r"\byour name is\s+(?:now\s+)?",
    r"\byour name(?:'s| will be| shall be)\s+",
    r"\byou(?:'re| are) called\s+",
    r"\byou(?:'ll| will) be called\s+",
    r"\bi(?:'ll| will| shall)? call you\s+",
    r"\bwe(?:'ll| will| shall)? call you\s+",
    r"\bi(?: hereby)? name you\s+",
    r"\bcall yourself\s+",
    r"\bfrom now on,? you are\s+",
]
_WORD = r"[\"'\u201c\u2018]?([A-Za-z\u00C0-\u017F][\w\u00C0-\u017F'-]{0,23})"
#: Words that follow those phrases without being a name ("your name is not ...").
_NOT_NAMES = {"not", "what", "who", "a", "an", "the", "it", "that", "this", "something",
              "nothing", "no", "yes", "mine", "yours", "here", "there", "now", "later",
              "soon", "secret", "unknown", "nobody", "someone", "anything", "too", "very",
              "so", "and", "or", "but", "if", "when", "because"}


def given_name(text: str) -> Optional[str]:
    """The name a sentence gives its listener, if it gives one: ``"your name is nova"``
    → ``"Nova"``; ``"I'll call you Ada Lovelace"`` → ``"Ada Lovelace"``. A question
    ("what is your name?"), a refusal ("your name is not ...") gives none."""
    text = (text or "").strip()
    if not text or text.endswith("?"):
        return None
    for phrase in _PHRASES:
        match = re.search(phrase + _WORD + r"(?:\s+" + _WORD + r")?", text, flags=re.IGNORECASE)
        if match is None:
            continue
        first, second = match.group(1), match.group(2)
        if first.lower() in _NOT_NAMES:
            return None
        words = [first]
        # A second word belongs to the name only if it was written as part of a name.
        if second and second[:1].isupper() and first[:1].isupper() \
                and second.lower() not in _NOT_NAMES:
            words.append(second)
        return " ".join(w[:1].upper() + w[1:] for w in words)[:40]
    return None


@dataclass
class Naming:
    """One naming: the name, who gave it, when, and how."""

    name: str
    given_by: str
    at: float
    how: str = "said in the world"


@dataclass
class Identity:
    """Its name and how it came by it, kept beside the checkpoint."""

    path: Optional[Path] = None
    name: Optional[str] = None
    handle: str = HANDLE
    history: List[Naming] = field(default_factory=list)

    # ------------------------------------------------------------ persistence
    @staticmethod
    def path_for(checkpoint) -> Path:
        """Where the identity of ``checkpoint`` is kept: ``<checkpoint>.identity.json``."""
        checkpoint = Path(checkpoint)
        return checkpoint.with_name(checkpoint.name + ".identity.json")

    @classmethod
    def load(cls, checkpoint, name: Optional[str] = None, given_by: str = "--name") -> "Identity":
        """Its identity as kept beside ``checkpoint``; ``name`` (``--name``) names it now
        if it is not already called that."""
        path = cls.path_for(checkpoint)
        identity = cls(path=path)
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                identity.name = data.get("name") or None
                identity.handle = data.get("handle") or HANDLE
                identity.history = [Naming(**entry) for entry in data.get("history", [])]
            except (OSError, ValueError, TypeError) as error:
                print(f"Its identity file {path} could not be read ({error}); it is kept "
                      f"aside and the name comes from --name or the owner.")
                os.replace(path, path.with_suffix(path.suffix + ".unreadable"))
        if name and name.strip() and name.strip() != identity.name:
            identity.give(name.strip(), given_by, how="given when it was started")
        return identity

    def save(self) -> None:
        """Write the identity file (atomically); nothing when it has no path."""
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(json.dumps({"name": self.name, "handle": self.handle,
                                         "history": [asdict(n) for n in self.history]},
                                        indent=1), encoding="utf-8")
        os.replace(temporary, self.path)

    # ---------------------------------------------------------------- naming
    @property
    def world_name(self) -> str:
        """What it joins a world as: its name, or the handle while it has none."""
        return self.name or self.handle

    @property
    def named(self) -> bool:
        """Whether it has a name."""
        return bool(self.name)

    def give(self, name: str, given_by: str, how: str = "said in the world") -> Naming:
        """Take ``name`` from ``given_by``, record the naming and save. Returns the naming."""
        naming = Naming(name=name, given_by=given_by, at=time.time(), how=how)
        self.name = name
        self.history.append(naming)
        self.save()
        return naming

    def hear(self, text: str, speaker: str, owner: str) -> Optional[str]:
        """The new name if ``speaker`` is the owner and ``text`` gives it one it does not
        already have; otherwise None (anyone else saying it changes nothing)."""
        if not owner or (speaker or "").strip().lower() != owner.strip().lower():
            return None
        name = given_name(text)
        if not name or name == self.name:
            return None
        return name

    def describe(self) -> str:
        """One sentence for its owner: its name and who gave it, or that it has none yet."""
        if not self.name:
            return "It has no name yet (its owner can give it one in the world: \"your name is ...\")."
        last = self.history[-1] if self.history else None
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(last.at)) if last else ""
        return (f"Its name is {self.name}" + (f", given by {last.given_by} ({last.how}, {when})"
                                              if last else "") + ".")


def remember_naming(self_model, naming: Naming, journal: Optional[Path] = None,
                    age_years: float = 0.0, previous: Optional[str] = None) -> None:
    """Its autobiography and what it was told keep the naming (the night consolidates the
    journal into the weights)."""
    text = (f"{naming.given_by} gave me my name: {naming.name}."
            + (f" Before, I was called {previous}." if previous else
               " Before, I had no name."))
    if self_model is not None and callable(getattr(self_model, "remember_self", None)):
        self_model.remember_self(kind="name", text=text, state=None, age_years=age_years,
                                 source="told", salience=1.0)
    if journal is not None:
        journal = Path(journal)
        journal.parent.mkdir(parents=True, exist_ok=True)
        with journal.open("a", encoding="utf-8") as handle:
            handle.write(f"What is your name?\nMy name is {naming.name}.\n\n"
                         f"Who gave you your name?\n{naming.given_by} gave me my name, "
                         f"{naming.name}.\n\n")
