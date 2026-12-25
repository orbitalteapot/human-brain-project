"""The README's "Start here" is the real first day, and every command it gives exists.

The first day is ``docs/setup.md``'s first-day checklist: enrol the owner, start the life,
two accelerated days, then visit with the Godot client or type on ``/mind``. "Start here"
leads with its short version and links it; the training pipeline follows as another way.
Every ``python`` command there names a script that is in the repository, and every flag
it gives is one that script takes; the unit, the visit client's flags and the page are there.
"""

from __future__ import annotations

import re
import shlex
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _start_here() -> str:
    text = (REPO / "README.md").read_text(encoding="utf-8")
    begin = text.index("\n## Start here\n")
    end = text.index("\n## ", begin + 1)
    return text[begin:end]


def _commands(section: str):
    """Every ``python ...`` command in the section's code blocks and inline code, whole
    (continued lines joined)."""
    blocks = re.findall(r"```bash\n(.*?)```", section, flags=re.S)
    lines = [line.strip() for block in blocks for line in block.replace("\\\n", " ").splitlines()]
    lines += re.findall(r"`([^`\n]+)`", re.sub(r"```.*?```", "", section, flags=re.S))
    for line in lines:
        line = line.split("#", 1)[0].strip()
        for part in line.split("&&"):
            part = part.replace("$(", " ").replace(")", " ")             # GODOT=$(python ...)
            words = shlex.split(part.replace("<", "'<").replace(">", ">'"))
            at = words.index("python") if "python" in words else -1
            if at >= 0 and len(words) > at + 1 and words[at + 1].endswith(".py"):
                yield words[at + 1:]


def test_start_here_leads_with_the_first_day_checklist():
    section = _start_here()
    setup = (REPO / "docs" / "setup.md").read_text(encoding="utf-8")
    assert "\n## The first-day checklist\n" in setup
    assert "(docs/setup.md#the-first-day-checklist)" in section
    steps = [section.index(words) for words in ("**Enrol the owner**", "**Start the life.**",
                                                "**Two accelerated days.**", "**Visit it.**")]
    assert steps == sorted(steps)
    pipeline = section.index("run_pipeline.py")
    assert steps[-1] < pipeline and "### Another way" in section[steps[-1]:pipeline]
    assert "/mind" in section and "./hbp visit" in section and "enrol_owner.py" in section


def test_every_command_in_start_here_exists_with_its_flags():
    seen = set()
    for words in _commands(_start_here()):
        script = REPO / words[0]
        assert script.is_file(), words[0]
        source = script.read_text(encoding="utf-8")
        for flag in (w.split("=", 1)[0] for w in words[1:] if w.startswith("--")):
            assert f'"{flag}"' in source, f"{words[0]} takes no {flag}"
        seen.add(words[0])
    assert {"scripts/enrol_owner.py", "run_pipeline.py", "talk.py",
            "selfcheck.py", "scripts/preflight.py", "scripts/fetch_corpora.py", "scripts/transcode_life.py",
            "scripts/index_corpus.py"} <= seen, seen
    assert (REPO / "deploy" / "systemd" / "hbp-life.service").is_file()
    # Every ./hbp command it names is one ./hbp has; ./hbp visit starts the visit client
    # with the client's own options.
    hbp = (REPO / "hbp").read_text(encoding="utf-8")
    named = set(re.findall(r"\./hbp ([a-z][a-z-]*)", _start_here()))
    assert {"setup", "fetch", "up", "check", "enrol", "visit", "visitors"} <= named, named
    for command in named:
        assert f'sub.add_parser("{command}"' in hbp, f"./hbp has no {command}"
    visit = (REPO / "world" / "realistic" / "scripts" / "main.gd").read_text(encoding="utf-8")
    for flag in ("--visit", "--name", "--mic", "--tts", "--join-token-file"):
        assert flag in visit and f'"{flag}"' in hbp, flag
    assert (REPO / "brain" / "interface" / "static" / "mind.html").is_file()
