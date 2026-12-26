"""Names found in text in every spelling: the one matcher that forgetting
(``governance.Redactor``), pseudonymising (``export.Pseudonymiser``) and a plan's check
for names (``_rigour.names_in``) share.

A name is compared as ``world.join_tokens.fold_name`` folds it, the normalisation the
registry's ``find`` and the digests of withdrawn names use too: whatever its letter case,
its letters' folded forms (``Weiß`` as ``WEISS``, ``KİM`` and ``Kım`` as ``Kim``), and its
accents written composed, decomposed or not at all (``José``, ``Jose`` + a combining
accent, ``Jose``). Text is folded the same way, one character at a time, keeping where
each folded character came from, so a name found is replaced where it stands in the text
as written, its combining accents with it. A name that is also a common word (``Will``)
may be asked for in its own letter case (``keep_case``): its accents are still folded.

No external services: the standard library.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from typing import Callable, Dict, Iterable, List, Optional, Tuple

from world.join_tokens import fold_name


@lru_cache(maxsize=1 << 16)
def _fold_char(char: str, keep_case: bool) -> str:
    """One character as ``fold_name`` folds it (``keep_case``: its accents and
    compatibility forms only, not its letter case)."""
    text = unicodedata.normalize("NFKD", char)
    if not keep_case:
        text = unicodedata.normalize("NFKD", text.casefold())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return text if keep_case else text.replace("\u0131", "i")


def fold_text(text: str, keep_case: bool = False) -> Tuple[str, Optional[List[int]]]:
    """``text`` folded as names are, and where in ``text`` each folded character came
    from (``None``: one for one, each in its own place, as for text in ASCII)."""
    if text.isascii():
        return (text if keep_case else text.lower()), None
    out: List[str] = []
    where: List[int] = []
    for index, char in enumerate(text):
        folded = _fold_char(char, keep_case)
        out.append(folded)
        where.extend([index] * len(folded))
    return "".join(out), where


def fold_keeping_case(name: str) -> str:
    """A name folded as ``fold_name`` folds it but for its letter case: accents and
    compatibility forms only."""
    return " ".join("".join(_fold_char(c, True) for c in str(name or "")).split())


class NameFinder:
    """Finds ``names`` in text in every spelling (module docstring). ``keep_case(name)``:
    whether that name is matched in its own letter case only (a name that is also a common
    word)."""

    def __init__(self, names: Iterable[str], keep_case: Callable[[str], bool] = lambda name: False):
        self._folded: Dict[str, str] = {}             # folded name -> the name as first given
        self._sensitive: Dict[str, str] = {}          # the same, for names matched in their case
        for name in names:
            name = str(name or "").strip()
            if not name:
                continue
            if keep_case(name):
                key = fold_keeping_case(name)
                if key:
                    self._sensitive.setdefault(key, name)
            else:
                key = fold_name(name)
                if key:
                    self._folded.setdefault(key, name)
        self._patterns = [(pattern, keep, table) for pattern, keep, table in
                          ((self._compile(self._folded), False, self._folded),
                           (self._compile(self._sensitive), True, self._sensitive)) if pattern is not None]

    @staticmethod
    def _compile(names: Dict[str, str]) -> Optional["re.Pattern"]:
        keys = sorted((k for k in names if k), key=len, reverse=True)
        if not keys:
            return None
        body = "|".join(r"\s+".join(re.escape(word) for word in key.split()) for key in keys)
        return re.compile(r"(?<!\w)(?:" + body + r")(?!\w)")

    def __bool__(self) -> bool:
        return bool(self._patterns)

    def spans(self, text: str) -> List[Tuple[int, int, str]]:
        """``(start, end, name)`` for each name found in ``text``: where it stands in the
        text as written (its combining accents included), and the name as given to the
        finder. Overlapping finds keep the one that starts first, then the longest."""
        if not self._patterns or not isinstance(text, str) or not text:
            return []
        found: List[Tuple[int, int, str]] = []
        for pattern, keep, table in self._patterns:
            folded, where = fold_text(text, keep)
            for match in pattern.finditer(folded):
                start, end = match.start(), match.end()
                if where is not None:
                    start, end = where[start], where[end - 1] + 1
                while end < len(text) and unicodedata.combining(text[end]):
                    end += 1
                key = " ".join(match.group(0).split())
                found.append((start, end, table.get(key, key)))
        found.sort(key=lambda item: (item[0], -(item[1] - item[0])))
        kept: List[Tuple[int, int, str]] = []
        for item in found:
            if not kept or item[0] >= kept[-1][1]:
                kept.append(item)
        return kept

    def sub(self, text: str, replace: Callable[[str], str]) -> str:
        """``text`` with each name found replaced by ``replace(name)`` (the name as given to
        the finder)."""
        spans = self.spans(text)
        if not spans:
            return text
        out, at = [], 0
        for start, end, name in spans:
            out += [text[at:start], replace(name)]
            at = end
        out.append(text[at:])
        return "".join(out)

    def holds(self, text: str) -> bool:
        """Whether ``text`` holds any of the names."""
        if not isinstance(text, str) or not text:
            return False
        return any(pattern.search(fold_text(text, keep)[0]) for pattern, keep, _ in self._patterns)
