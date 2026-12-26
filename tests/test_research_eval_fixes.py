"""What the lint pass over brain/research and brain/eval found, held to.

* The research layer parses on the Pythons ./hbp runs on (3.9 and newer, ruff.toml): the
  milestones report built a chart grid in an f-string whose braces held a string in the
  f-string's own quotes, which only Python 3.12 and later can parse, so on 3.9-3.11 the
  module did not import at all.
* ``/people`` shows one voice-print count per person, the most meetings any of their prints
  (one per speaker model) holds, whatever order the prints were made in.
"""

from __future__ import annotations

import io
import sys
import tokenize
from pathlib import Path
from types import SimpleNamespace
from typing import List

import pytest

ROOT = Path(__file__).resolve().parents[1]
AREAS = ("brain/research", "brain/eval")


def _before_3_12(source: str, name: str = "<source>") -> List[str]:
    """What in ``source`` (tokenized by Python 3.12 or later) only 3.12 and later can parse:
    a string inside an f-string's braces in that f-string's own quotes (one quote; or three,
    for a triple-quoted f-string), or a backslash in such a string."""
    found: List[str] = []
    open_fstrings: List[str] = []                 # the quotes of each f-string we are inside
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        kind = tokenize.tok_name[token.type]
        if kind in ("STRING", "FSTRING_START") and open_fstrings:
            text = token.string.lstrip("rRbBuUfF")
            quote = text[:3] if text[:3] in ('"""', "'''") else text[:1]
            outer = open_fstrings[-1]
            if quote == outer or (len(outer) == 3 and quote == outer[:1] * 3):
                found.append(f"{name}:{token.start[0]} the f-string's own quote {outer} inside its braces")
            if kind == "STRING" and "\\" in token.string:
                found.append(f"{name}:{token.start[0]} a backslash inside an f-string's braces")
        if kind == "FSTRING_START":
            text = token.string.lstrip("rRbBuUfF")
            open_fstrings.append(text[:3] if text[:3] in ('"""', "'''") else text[:1])
        elif kind == "FSTRING_END":
            open_fstrings.pop()
    return found


def _area_files() -> List[Path]:
    return sorted(p for area in AREAS for p in (ROOT / area).rglob("*.py"))


@pytest.mark.skipif(sys.version_info < (3, 12), reason="3.12's tokenizer shows f-strings' insides")
def test_the_check_finds_the_f_string_the_milestones_report_had():
    old = ("html = (f'<div class=\"grid2\">{\"\".join(charts) if charts else "
           "'<p class=\"empty\">No trajectories defined.</p>'}'\n        '</div>')\n")
    assert _before_3_12(old)
    assert not _before_3_12("html = f'<div>{drawn}</div>' + f\"{'a'}\" + f'''{'b'}'''\n")


def test_research_and_instruments_parse_before_python_3_12():
    problems: List[str] = []
    for path in _area_files():
        source = path.read_text(encoding="utf-8")
        name = path.relative_to(ROOT).as_posix()
        if sys.version_info >= (3, 12):
            problems += _before_3_12(source, name)
        else:
            try:
                compile(source, name, "exec")
            except SyntaxError as error:
                problems.append(f"{name}:{error.lineno} {error.msg}")
    assert not problems, "\n".join(problems)


def _person(pid: str, name: str):
    return SimpleNamespace(pid=pid, name=name, owner=False, last_seen=0.0, facts=[],
                           familiarity=lambda: 0.5)


def test_people_shows_the_most_meetings_any_voice_print_holds():
    from brain.eval.memory import people_command

    anna = _person("p1", "Anna")
    prints = {  # two speaker models, the older one with more meetings
        "print:older": {"p1": SimpleNamespace(counts=[1.0] * 5)},
        "print:newer": {"p1": SimpleNamespace(counts=[1.0] * 2)},
    }

    class People(list):
        banks = {"p1": {"voice": [0, 1, 2]}}

        def describe(self, person, now):
            return person.name

    people = People([anna])
    people.prints = SimpleNamespace(prints=prints)
    life = SimpleNamespace(people=people, now=lambda: 0.0, voices=None)
    line = next(text for text in people_command(life) if "Anna" in text)
    assert "voice print (5)" in line and "voice (3)" in line       # not the newer print's 2
