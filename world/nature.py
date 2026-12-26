"""What the people say about what they are: the owner's decision, enforced.

The people of the house are small models playing roles (``docs/people.md``). The owner
decides when and how the being learns that. So a person never claims to be human and
never reveals that they are a model; asked what they are, they deflect to the owner.

Two checks, both read from the household file's ``nature`` section (regular expressions
the realistic world reads too, so both worlds agree):

* ``asks(text)``: is this a question about what someone here is ("what are you?", "are
  you human?", "is this real?")? Such a question is answered with the deflection, by
  the world, and never by a model.
* ``guard(text)``: would this line break the rule (a claim to be human, or a revelation:
  "as an AI…", "I'm just a model", "this is a simulation")? Then the whole line is
  replaced by the deflection, and the replacement is logged.
"""

from __future__ import annotations

import re
from collections import deque
from typing import Deque, Dict, Optional, Tuple

DEFLECTION = "That's a question for the owner."


class Nature:
    """The rule about what the people say they are, as one household file states it: the
    questions answered with the deflection, and the patterns of a claim or a revelation that
    replace a line with it. Every replaced line is kept in ``log`` (the newest 1,000)."""

    def __init__(self, spec: Optional[Dict[str, object]] = None):
        spec = dict(spec or {})
        self.deflection = str(spec.get("deflection") or DEFLECTION)
        self.rule = str(spec.get("rule") or "")
        self.questions = [re.compile(p) for p in spec.get("questions", [])]
        self.claims = [re.compile(p) for p in spec.get("claims", [])]
        self.revelations = [re.compile(p) for p in spec.get("revelations", [])]
        self.log: Deque[Tuple[str, str, str]] = deque(maxlen=1000)    # (who, why, original line)

    def asks(self, text: str) -> bool:
        """Whether this is a question about what someone here (or this place) is."""
        text = " ".join(str(text).split())
        return any(p.search(text) for p in self.questions)

    def breaks(self, text: str) -> Optional[str]:
        """'claim' or 'revelation' if this line breaks the rule, else None."""
        text = " ".join(str(text).split())
        if any(p.search(text) for p in self.claims):
            return "claim"
        if any(p.search(text) for p in self.revelations):
            return "revelation"
        return None

    def guard(self, text: str, who: str = "") -> Tuple[str, Optional[str]]:
        """(the line to speak, why it was replaced or None)."""
        why = self.breaks(text)
        if why is None:
            return text, None
        self.log.append((who, why, str(text)))
        return self.deflection, why


def default_nature() -> Nature:
    """The rule of the default household file."""
    from .people import load_household
    return Nature(load_household().get("nature"))
